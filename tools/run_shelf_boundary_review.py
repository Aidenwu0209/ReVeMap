"""Opt-in multi-camera review of wall labels adjacent to existing shelf geometry."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import shelf_boundary_review
import shelf_camera
import shelf_contours
from observed_color_guard import coordinates
from plyfile import PlyData
from retain_witnessed_doors import estimated_poses
from shelf_boundary_review import SHELF_WORDS
from shelf_camera import RIVALS
from threadpoolctl import threadpool_limits


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def mask_inputs(root, sources):
    records = {}
    mappings = {}
    for name in ("open", "general", "indoor", "fresh"):
        source = sources[name]
        index = checked(root / source["index"]["path"], source["index"]["sha256"])
        base = root / source["directory"] if "directory" in source else index.parent
        rows = {}
        for row in read(index)["frames"]:
            if name == "open":
                if not row["count"]:
                    continue
                id_ = int(row["frame_id"])
                file = base / row["file"]
                sha = row["sha256"]
            else:
                id_ = int(row["frame"])
                file = base / row.get("file", f"{id_:06d}.npz")
                sha = row["sha"]
            if id_ in rows:
                raise ValueError(f"Duplicate frame {id_} in {name}")
            rows[id_] = (file, sha)
        records[name] = rows
        if name != "open":
            reference = source["label_map"]
            table = read(checked(root / reference["path"], reference["sha256"]))
            if "field" in reference:
                table = table[reference["field"]]
            mappings[name] = tuple(
                [int(k) for k, v in table.items() if v.strip().casefold() in terms]
                for terms in (SHELF_WORDS, RIVALS)
            )
    return records, mappings


def run(inputs, destination, policy):
    if policy not in {"area", "contour"}:
        raise ValueError("Unknown shelf review policy")
    method = shelf_contours if policy == "contour" else shelf_boundary_review
    camera_method = shelf_contours if policy == "contour" else shelf_camera
    inputs = Path(inputs)
    root = inputs.resolve().parent
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Choose a fresh destination")
    cfg = read(inputs)

    def path(name):
        item = cfg[name]
        return checked(root / item["path"], item["sha256"])

    classes_path = path("classes")
    classes = read(classes_path)
    source = path("map")
    doc = PlyData.read(source, mmap="c")
    v = doc["vertex"].data

    def seed(name):
        if cfg[name]["classes_sha256"] != cfg["classes"]["sha256"]:
            raise ValueError("Map vocabulary differs")
        other = PlyData.read(path(name), mmap="r")["vertex"].data
        if len(v) != len(other) or any(
            not np.array_equal(other[k], v[k])
            for k in ("x", "y", "z", "red", "green", "blue")
        ):
            raise ValueError(f"{name} geometry differs from the reviewed surface")
        return np.array(other["semantic_id"], copy=True)

    if cfg["map"]["classes_sha256"] != cfg["classes"]["sha256"]:
        raise ValueError("Reviewed map vocabulary differs")
    previous = seed("previous_map")
    raw = seed("seed_map") if "seed_map" in cfg else previous
    with np.load(path("surface_observations"), allow_pickle=False) as z:
        prefix = cfg["surface_observations"].get("prefix", "general_")
        g = {k: z[prefix + k] for k in ("inverse", "xyz", "rgb")}
    if len(g["inverse"]) != len(v):
        raise ValueError("Surface grid and map vertex order differ")
    if "grounded_name_id" not in v.dtype.names:
        raise ValueError("Reviewed surface must include grounded name provenance")
    sensor = path("sensor")
    pos = np.array(coordinates(v), copy=True)
    streams = []
    last = 0
    for row in cfg["registered_streams"]:
        lo, hi = int(row["begin"]), int(row["end"])
        traj = row["trajectory"]
        if not (last <= lo < hi <= len(v)):
            raise ValueError("Overlapping or invalid camera branch")
        last = hi
        if "registered_geometry" in row:
            ref = row["registered_geometry"]
            survey = PlyData.read(checked(root / ref["path"], ref["sha256"]), mmap="r")[
                "vertex"
            ].data
            if len(survey) != hi - lo or any(
                not np.array_equal(survey[k], v[k][lo:hi])
                for k in ("red", "green", "blue")
            ):
                raise ValueError("Registered geometry has a different vertex order")
            pos[lo:hi] = coordinates(survey)
        poses, _ = estimated_poses(checked(root / traj["path"], traj["sha256"]))
        streams.append((lo, hi, poses))
    if not streams:
        raise ValueError("At least one registered camera stream is required")
    records, mappings = mask_inputs(root, cfg["masks"])
    blocked = {int(f) + delta for f in cfg["excluded_frames"] for delta in range(-3, 4)}
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        geo = method.geometry(v, previous, raw, classes, g)
        if geo is None:
            ix = np.empty(0, "i4")
            word = v["semantic_id"][ix]
            camera = {"used_frames": [], "groups": 0}
        else:
            evidence, camera = camera_method.collect(
                v, geo, g, pos, streams, sensor, records, blocked, mappings, checked
            )
            ix, word = method.propose(v, previous, raw, g, geo, evidence)
    if set(camera["used_frames"]) & blocked:
        raise ValueError("A reserved camera frame was consumed")
    updated_ids = v["instance_id"][ix].copy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as td:
        stage = Path(td) / "result"
        stage.mkdir()
        np.savez_compressed(
            stage / "shelf_update.npz",
            vertex=ix,
            semantic_id=word,
            instance_id=updated_ids,
        )
        v["semantic_id"][ix] = word
        v["display_semantic_id"][ix] = word
        doc.write(stage / "map_labeled.ply")
        shutil.copyfile(classes_path, stage / "classes.json")
        receipt = {
            "scene": cfg["scene"],
            "policy": policy,
            "map_sha256": digest(stage / "map_labeled.ply"),
            "classes_sha256": digest(stage / "classes.json"),
            "previous_sha256": cfg["map"]["sha256"],
            "patch_sha256": digest(stage / "shelf_update.npz"),
            "changed": len(ix),
            "registered_manifest_sha256": digest(inputs),
            "camera": camera,
        }
        (stage / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8"
        )
        stage.rename(destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Hash-checked scene, camera, and raw mask manifest",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh output directory"
    )
    parser.add_argument(
        "--policy",
        choices=("area", "contour"),
        required=True,
        help="Use the surface or camera-silhouette policy",
    )
    args = parser.parse_args()
    r = run(args.inputs, args.output, args.policy)
    print(r["scene"], r["changed"], r["map_sha256"])
