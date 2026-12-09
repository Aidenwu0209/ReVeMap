"""Review prior shelf-to-wall changes using new CPU OWLv2 views and measured RGB-D geometry."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from observed_color_guard import coordinates
from plyfile import PlyData
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses
from run_shelf_boundary_review import checked, digest, read
from shelf_boundary_review import SHELF_WORDS, term_ids
from shelf_contours import geometry
from shelf_owl_gate import consensus, view_votes
from shelf_owl_views import select_cameras
from threadpoolctl import threadpool_limits


def registered(vertices, root, description):
    result = np.array(coordinates(vertices), copy=True)
    branches = []
    last = 0
    for row in description:
        lo, hi = int(row["begin"]), int(row["end"])
        ref = row["trajectory"]
        if not 0 <= last <= lo < hi <= len(vertices):
            raise ValueError("Invalid or overlapping camera branch")
        last = hi
        if "registered_geometry" in row:
            g = row["registered_geometry"]
            p = PlyData.read(checked(root / g["path"], g["sha256"]), mmap="r")[
                "vertex"
            ].data
            if len(p) != hi - lo or any(
                not np.array_equal(p[k], vertices[k][lo:hi])
                for k in ("red", "green", "blue")
            ):
                raise ValueError("Camera surface does not match vertex order")
            result[lo:hi] = coordinates(p)
        branches.append(
            (lo, hi, estimated_poses(checked(root / ref["path"], ref["sha256"]))[0])
        )
    if not branches:
        raise ValueError("At least one estimated camera branch is required")
    return result, branches


def run(inputs, assets, detector_python, output):
    inputs = Path(inputs)
    root = inputs.resolve().parent
    cfg = read(inputs)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")

    def ref(name):
        return checked(root / cfg[name]["path"], cfg[name]["sha256"])

    vocabulary = ref("classes")
    cl = read(vocabulary)
    if any(
        cfg[k]["classes_sha256"] != cfg["classes"]["sha256"]
        for k in ("map", "previous_map")
    ):
        raise ValueError("Different vocabularies")
    doc = PlyData.read(ref("map"), mmap="c")
    v = doc["vertex"].data
    older = PlyData.read(ref("previous_map"), mmap="r")["vertex"].data
    if len(v) != len(older) or any(
        not np.array_equal(v[k], older[k])
        for k in ("x", "y", "z", "red", "green", "blue")
    ):
        raise ValueError("Different input geometry")
    prior = older["semantic_id"]
    sensor = ref("sensor")
    with np.load(ref("surface_observations"), allow_pickle=False) as z:
        prefix = cfg["surface_observations"].get("prefix", "general_")
        g = {k: z[prefix + k] for k in ("inverse", "xyz", "rgb")}
    if len(g["inverse"]) != len(v):
        raise ValueError("Observation vertex order differs")
    pos, branches = registered(v, root, cfg["registered_streams"])
    cams = cfg["owl_camera_exclusions"]
    idx = np.flatnonzero(
        np.isin(prior, term_ids(cl, SHELF_WORDS))
        & np.isin(v["semantic_id"], term_ids(cl, {"wall"}))
        & (v["grounded_name_id"] <= 0)
    ).astype("i4")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=output.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "result"
        images = stage / "views"
        images.mkdir(parents=True)
        frames = select_cameras(
            sensor,
            pos,
            branches,
            v,
            idx,
            cams["previous_voting_frames"],
            cfg["excluded_frames"],
            cams["native_semantic_frames"],
            images,
        )
        framefile = images / "views.json"
        framefile.write_text(
            json.dumps({"scene": cfg["scene"], "frames": frames}), encoding="utf-8"
        )
        detected = stage / "owl_detections.json"
        if frames:
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                HIP_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            subprocess.run(
                [
                    str(detector_python),
                    str(Path(__file__).with_name("infer_shelf_owl.py")),
                    "--assets",
                    str(assets),
                    "--frames",
                    str(framefile),
                    "--output",
                    str(detected),
                ],
                env=env,
                check=True,
            )
        else:
            detected.write_text(
                json.dumps(
                    {
                        "scene": cfg["scene"],
                        "records": [],
                        "input_manifest_sha256": digest(framefile),
                    }
                ),
                encoding="utf-8",
            )
        evidence = read(detected)
        if evidence["scene"] != cfg["scene"] or evidence[
            "input_manifest_sha256"
        ] != digest(framefile):
            raise ValueError("Wrong detector frames")
        shape = {
            k: np.zeros(len(idx), bool)
            for k in ("good_owner", "bracket", "off_plane", "wall_like")
        }
        geom = geometry(v, prior, prior, cl, g) if len(idx) else None
        if geom is not None:
            loc = np.searchsorted(geom["index"], idx)
            ok = loc < len(geom["index"])
            loc = np.minimum(loc, len(geom["index"]) - 1)
            ok &= geom["index"][loc] == idx
            shape["good_owner"][ok] = geom["good_owner"][loc[ok]]
            for k in ("bracket", "off_plane", "wall_like"):
                shape[k] = geom[k][g["inverse"][idx]]
        counts = {
            k: np.zeros(len(idx), "u2")
            for k in ("vote", "front", "book", "board", "veto", "recognized", "seen")
        }
        cam = AlignedSensor(sensor)
        try:
            for fr, rec in zip(frames, evidence["records"], strict=True):
                if (
                    fr["frame"] != rec["frame"]
                    or fr["image_sha256"] != rec["image_sha256"]
                ):
                    raise ValueError("Mismatched image receipt")
                with np.load(
                    checked(images / fr["projection"], fr["projection_sha256"]),
                    allow_pickle=False,
                ) as z:
                    point = z["index"]
                    pixel = z["pixel"]
                    dep = cam.depth(fr["frame"])
                    if not np.array_equal(dep.ravel()[pixel], z["depth"]):
                        raise ValueError("Depth binding differs")
                    obs = view_votes(
                        pixel, dep, z["front"], z["occluded"], rec["boxes"]
                    )
                for k, accumulator in counts.items():
                    accumulator[point] += obs[k]
        finally:
            cam.close()
        chosen = idx[consensus(counts, shape)]
        words = prior[chosen]
        np.savez_compressed(
            stage / "shelf_update.npz",
            vertex=chosen,
            semantic_id=words,
            instance_id=v["instance_id"][chosen],
        )
        v["semantic_id"][chosen] = v["display_semantic_id"][chosen] = words
        doc.write(stage / "map_labeled.ply")
        shutil.copyfile(vocabulary, stage / "classes.json")
        receipt = {
            "scene": cfg["scene"],
            "parent_sha256": cfg["map"]["sha256"],
            "map_sha256": digest(stage / "map_labeled.ply"),
            "classes_sha256": digest(stage / "classes.json"),
            "patch_sha256": digest(stage / "shelf_update.npz"),
            "detector_sha256": digest(detected),
            "detector_weights_sha256": evidence.get("weights"),
            "inputs_sha256": digest(inputs),
            "candidates": len(idx),
            "changed": len(chosen),
            "frames": [f["frame"] for f in frames],
        }
        (stage / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8"
        )
        stage.rename(output)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="Local pretrained OWLv2 model with official.json and its SHA manifest",
    )
    parser.add_argument(
        "--detector-python",
        type=Path,
        default=Path(sys.executable),
        help="Python with torch, torchvision and transformers",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r = run(args.inputs, args.assets, args.detector_python, args.output)
    print(r["scene"], r["changed"], r["map_sha256"])
