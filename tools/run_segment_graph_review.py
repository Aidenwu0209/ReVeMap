"""Review an open map using geometric patches and observed object/relationship evidence on CPU."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from plyfile import PlyData
from threadpoolctl import threadpool_limits

from graph_gate import accept, candidates, forest_scores
from heavy_rgbd_camera import OPENING, WEAK
from observed_color_guard import coordinates
from observed_segment_graph import apply_votes, observation_votes
from retain_witnessed_doors import estimated_poses
from run_heavy_rgbd_review import digest, read, with_provenance
from segment_fusion import geometric_segments, segment_owners, segment_words


def checked(path, expected):
    path = Path(path)
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def read_surface(directory):
    receipt = read(directory / "receipt.json")
    p = checked(directory / "map_labeled.ply", receipt["map_sha256"])
    c = checked(directory / "classes.json", receipt["classes_sha256"])
    if "surface_evidence_sha256" not in receipt:
        raise ValueError("Export the upstream map with --save-fusion-evidence")
    packet = checked(
        directory / "surface_observations.npz", receipt["surface_evidence_sha256"]
    )
    with np.load(packet, allow_pickle=False) as data:
        parts = {
            group: {
                key[len(group) + 1 :]: data[key]
                for key in data.files
                if key.startswith(group + "_")
            }
            for group in ("general", "indoor", "anchors")
        }
    return PlyData.read(p, mmap=False), read(c), receipt, parts


def read_node_evidence(path, source):
    if path is None:
        return {"classes": [], "output_sha256": None}, {
            "node_ids": np.empty(0, dtype="i4"),
            "node_prob": np.empty((0, 0), dtype="f4"),
        }
    receipt = read(path)
    if (
        receipt["map_sha256"] != source["map_sha256"]
        or receipt["classes_sha256"] != source["classes_sha256"]
    ):
        raise ValueError(
            "SceneGraphFusion witness belongs to another map or vocabulary"
        )
    with np.load(
        checked(path.with_suffix(".npz"), receipt["output_sha256"]),
        allow_pickle=False,
    ) as z:
        network = {k: z[k] for k in ("node_ids", "node_prob")}
    return receipt, network


def forest_bank(path, scene):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        room = re.fullmatch(r"(scene\d+)(?:_\d+)?", scene)
        folds = {
            key.split("_")[0]: str(value) for key, value in manifest["folds"].items()
        }
        fold = folds.get(room[1], "all") if room else "all"
        selected = manifest["models"][fold]
        if room and any(s.split("_")[0] == room[1] for s in selected["training"]):
            raise ValueError(
                "A calibration room must use a model that excluded that physical room"
            )
        result = []
        for name in ("extra", "forest"):
            payload = archive.read(f"{fold}/{name}.npz")
            if sha256(payload).hexdigest() != selected["models"][name]["sha"]:
                raise ValueError(f"Invalid {name} model")
            with np.load(BytesIO(payload), allow_pickle=False) as f:
                result.append(dict(f))
    return result, fold


def consistent_owners(
    old_words, old_ids, words, geometry_ids, observed_words, observed_ids, classes
):
    names = [
        classes.get(str(k), "").strip().casefold()
        for k in range(max(map(int, classes)) + 1)
    ]
    opening = np.isin(names, list(OPENING | {"blinds"}))[old_words]
    eligible = (
        (old_ids <= 0) & ~opening & (observed_words == words) & (observed_ids > 0)
    )
    eligible &= (geometry_ids <= 0) | (geometry_ids == observed_ids)
    result = geometry_ids.copy()
    result[eligible] = observed_ids[eligible]
    result[opening] = old_ids[opening]
    return result


def restore_open_terms(vertices, classes, native, word, owner):
    # Protect the scene's literal open terms even if benchmark spelling normalization merges two names.
    native_words = {w.strip().casefold() for w in native.values()}
    open_id = np.array(
        [
            classes.get(str(k), "").strip().casefold() not in native_words | WEAK
            for k in range(max(map(int, classes)) + 1)
        ]
    )[vertices["semantic_id"]]
    retained = (word != vertices["semantic_id"]) & (
        open_id | (vertices["grounded_name_id"] > 0)
    )
    word[retained] = vertices["semantic_id"][retained]
    owner[retained] = vertices["instance_id"][retained]


def review(
    vertices,
    classes,
    native,
    general,
    indoor,
    anchors,
    cut,
    ballots,
    metadata,
    network,
    forests,
):
    patches, neighbors = geometric_segments(general["xyz"], general["rgb"])
    first = segment_words(
        vertices, classes, native, general, indoor, patches, neighbors
    )
    geometry_ids = segment_owners(vertices, first, classes, general, patches, cut)
    # The model saw coverage counts only for cells with at least one identifiable object vote.
    evidence = dict(
        ballots, observed=np.where(ballots["votes"] > 0, ballots["observed"], 0)
    )
    reverse, row, proposed, X = candidates(
        vertices,
        classes,
        native,
        general,
        indoor,
        anchors,
        patches,
        first,
        evidence,
        metadata,
        network,
    )
    score = [forest_scores(forest, X) for forest in forests]
    limits = (0.24, 0.15, 0.055)
    word = accept(vertices, classes, native, reverse, row, proposed, *score, limits)
    old_ids = vertices["instance_id"]
    geometry_ids = np.where((old_ids <= 0) & (word == first), geometry_ids, old_ids)
    observed_words, observed_ids = apply_votes(
        vertices, classes, native, general, indoor, ballots
    )
    owner = consistent_owners(
        vertices["semantic_id"],
        old_ids,
        word,
        geometry_ids,
        observed_words,
        observed_ids,
        classes,
    )
    restore_open_terms(vertices, classes, native, word, owner)
    if (
        not np.array_equal(old_ids[old_ids > 0], owner[old_ids > 0])
        or not np.isin(np.unique(owner), np.unique(old_ids)).all()
    ):
        raise ValueError("Physical identity changed")
    return word, owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--surface",
        type=Path,
        required=True,
        help="Upstream map exported with --save-fusion-evidence",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Original scene input manifest for the upstream CPU export",
    )
    parser.add_argument(
        "--detections",
        type=Path,
        required=True,
        help="Open-text detections.json with frame mask receipts",
    )
    parser.add_argument(
        "--witness",
        type=Path,
        help="Optional SceneGraphFusion probability sidecar for this exact map",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="Override the bundled calibration selected for the available node evidence",
    )
    parser.add_argument(
        "--views",
        type=int,
        default=None,
        help="Maximum distinct candidate cameras (default 32 ScanNet, 48 Orbbec)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh output directory"
    )
    args = parser.parse_args()
    if args.output.exists() or (args.views is not None and args.views < 1):
        parser.error("Use a fresh destination and a positive camera limit")
    cfg = read(args.inputs)
    doc, classes, source, data = read_surface(args.surface)
    vertices = with_provenance(doc["vertex"].data)
    g, ind, anc = (data[k] for k in ("general", "indoor", "anchors"))
    if len(g["inverse"]) != len(vertices):
        raise ValueError("Point order differs from surface observations")
    root = args.inputs.resolve().parent
    sensor = checked(root / cfg["sensor"], source["surface_sensor_sha256"])
    native = read(
        checked(root / cfg["native_classes"], source["native_classes_sha256"])
    )

    def registration(name):
        return checked(root / cfg[name], source["registered_inputs_sha256"][name])

    receipt, network = read_node_evidence(args.witness, source)
    ds = read(args.detections)
    scene = str(ds["scene"])
    if cfg.get("scene", scene) != scene or receipt.get("scene", scene) != scene:
        raise ValueError("Camera detections and map scene differ")
    if Path(sensor).stem != scene and "scene" not in cfg:
        raise ValueError(
            "Specify scene in the input manifest when the camera archive has a different name"
        )
    model_name = (
        "segment_graph_v1.zip" if args.witness else "segment_graph_no_nodes_v1.zip"
    )
    calibration = (
        args.calibration
        or Path(__file__).resolve().parents[1] / "src/revemap/resources" / model_name
    )
    bank, fold = forest_bank(calibration, scene)
    cut = int(cfg.get("primary_vertices", len(vertices)))
    pos = np.array(coordinates(vertices), copy=True)
    if not 0 < cut <= len(pos):
        raise ValueError("Invalid point split")
    if "registered_primary_map" in cfg:
        ref = PlyData.read(registration("registered_primary_map"))["vertex"].data
        if len(ref) != cut or any(
            not np.array_equal(ref[k], vertices[k][:cut])
            for k in ("red", "green", "blue")
        ):
            raise ValueError("Registered map point order differs")
        pos[:cut] = coordinates(ref)
    branches = [(0, cut, estimated_poses(registration("primary_trajectory"))[0])]
    if cut < len(pos) and "secondary_trajectory" in cfg:
        branches.append(
            (cut, len(pos), estimated_poses(registration("secondary_trajectory"))[0])
        )
    reserved = {
        int(f) + delta for f in cfg.get("excluded_frames", []) for delta in range(-3, 4)
    }
    rows = {int(r["frame_id"]): r for r in ds["frames"] if r["count"]}
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        votes = observation_votes(
            vertices,
            classes,
            g,
            pos,
            branches,
            sensor,
            args.detections.parent,
            rows,
            reserved,
            checked,
            args.views or (32 if scene.startswith("scene") else 48),
        )
        word, owners = review(
            vertices,
            classes,
            native,
            g,
            ind,
            anc,
            cut,
            votes,
            receipt,
            network,
            bank,
        )
    edits = int(np.count_nonzero(word != vertices["semantic_id"]))
    attachments = int(np.count_nonzero(owners != vertices["instance_id"]))
    original = doc["vertex"].data
    original["semantic_id"] = original["display_semantic_id"] = word
    original["instance_id"] = owners
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "graph"
        stage.mkdir()
        doc.write(stage / "map_labeled.ply")
        shutil.copyfile(args.surface / "classes.json", stage / "classes.json")
        result = dict(
            scene=scene,
            map_sha256=digest(stage / "map_labeled.ply"),
            parent_sha256=source["map_sha256"],
            classes_sha256=source["classes_sha256"],
            vocabulary_source="upstream open map",
            detections_sha256=digest(args.detections),
            witness_sha256=receipt["output_sha256"],
            calibration_sha256=digest(calibration),
            model_fold=fold,
            frames=votes["frames"],
            independent_position_groups=votes["groups"],
            changed_words=edits,
            attached_existing_id=attachments,
            threshold="cautious",
        )
        (stage / "receipt.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        stage.rename(args.output)
    print(f"{scene}: {edits} word edits and {attachments} attachments to existing IDs")


if __name__ == "__main__":
    main()
