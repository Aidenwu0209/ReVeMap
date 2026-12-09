"""Review a ReVeMap open map with two local RGB models, measured surfaces and existing instance anchors on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def with_provenance(vertices):
    for field, default in (
        ("grounded_name_id", 0),
        ("native_source_semantic_id", -1),
        ("native_source_instance_id", 0),
    ):
        if field not in vertices.dtype.names:
            from numpy.lib.recfunctions import append_fields

            vertices = append_fields(
                vertices, field, np.full(len(vertices), default, "i4"), usemask=False
            )
    return vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="ReVeMap scene inputs with sensor, poses, map, classes and native_classes",
    )
    parser.add_argument(
        "--base-map",
        type=Path,
        help="A previous CPU-reviewed PLY in the same vertex order; overrides the manifest map",
    )
    parser.add_argument(
        "--base-sha256", help="Expected checksum of the optional base map"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--general-model",
        type=Path,
        required=True,
        help="Local ADE20K SegFormer-B2 model directory",
    )
    parser.add_argument(
        "--indoor-model",
        type=Path,
        required=True,
        help="Local ScanNet SegFormer-B4 model directory",
    )
    parser.add_argument(
        "--vision-python",
        default=sys.executable,
        help="Python with CPU-capable torch and transformers",
    )
    parser.add_argument(
        "--model-workers",
        type=int,
        choices=(1, 2),
        default=1,
        help="Run the two RGB models sequentially or concurrently",
    )
    parser.add_argument("--threads-per-model", type=int, default=2)
    parser.add_argument(
        "--indoor-precision", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--max-views",
        type=int,
        default=24,
        help="Maximum automatically selected cameras",
    )
    parser.add_argument(
        "--frames",
        type=Path,
        help="Optional frozen camera list; JSON list of frame IDs or a frames manifest",
    )
    parser.add_argument(
        "--anchor-map",
        type=Path,
        help="Optional paired reference for fitting local surface anchors; must share coordinates, point order and vocabulary with the base map",
    )
    parser.add_argument(
        "--save-fusion-evidence",
        action="store_true",
        help="Keep the registered RGB-D observations for the optional scene-graph export",
    )
    args = parser.parse_args()
    if min(args.threads_per_model, args.max_views) < 1:
        parser.error("Camera and thread counts must be positive")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    cfg = read(args.inputs)

    def checked(key):
        path = (args.inputs.resolve().parent / Path(cfg[key])).resolve()
        expected = cfg.get("sha256", {}).get(key)
        if expected and digest(path) != expected:
            raise ValueError(f"Input checksum differs for {key}")
        return path

    from heavy_rgbd_camera import project_ballots, select_views
    from heavy_rgbd_policy import review
    from observed_color_guard import coordinates
    from render_observed_camera import AlignedSensor
    from retain_witnessed_doors import estimated_poses

    start = time.monotonic()
    map_path = args.base_map.resolve() if args.base_map else checked("map")
    base_hash = digest(map_path)
    if args.base_sha256 and args.base_sha256 != base_hash:
        raise ValueError("Base map checksum differs")
    classes_path = checked("classes")
    classes = read(classes_path)
    native = read(checked("native_classes"))
    doc = PlyData.read(map_path, mmap=False)
    original = doc["vertex"].data
    required = {
        "x",
        "y",
        "z",
        "red",
        "green",
        "blue",
        "semantic_id",
        "display_semantic_id",
        "instance_id",
    }
    if not required.issubset(original.dtype.names):
        raise ValueError(
            "The source must contain RGB geometry, visible semantics and instance IDs"
        )
    if not np.array_equal(original["display_semantic_id"], original["semantic_id"]):
        raise ValueError("Map and displayed words differ")
    if len(original) == 0 or not set(
        map(str, np.unique(original["semantic_id"]))
    ).issubset(classes):
        raise ValueError("Empty map or missing display vocabulary entries")
    vertices = with_provenance(original)
    anchor_vertices = None
    if args.anchor_map:
        companion = PlyData.read(args.anchor_map)["vertex"].data
        if len(companion) != len(vertices) or any(
            not np.array_equal(companion[k], vertices[k])
            for k in ("x", "y", "z", "red", "green", "blue")
        ):
            raise ValueError("Paired anchor map differs in geometry or point order")
        if not set(map(str, np.unique(companion["semantic_id"]))).issubset(classes):
            raise ValueError("Paired anchor label is absent from the vocabulary")
        anchor_vertices = with_provenance(companion)
    cut = int(cfg.get("primary_vertices", len(vertices)))
    if not 0 < cut <= len(vertices):
        raise ValueError("Invalid primary vertex count")
    registered = np.array(coordinates(vertices), dtype="f4", copy=True)
    if "registered_primary_map" in cfg:
        p = PlyData.read(checked("registered_primary_map"))["vertex"].data
        if len(p) != cut or any(
            not np.array_equal(p[k], vertices[k][:cut])
            for k in ("red", "green", "blue")
        ):
            raise ValueError("Primary registration differs in vertex order")
        registered[:cut] = coordinates(p)
    branches = [(0, cut, estimated_poses(checked("primary_trajectory"))[0])]
    if cut < len(vertices) and "secondary_trajectory" in cfg:
        branches.append(
            (cut, len(vertices), estimated_poses(checked("secondary_trajectory"))[0])
        )
    poses = {}
    for _, _, stream in reversed(branches):
        poses.update(stream)
    excluded = {int(f) for f in cfg.get("excluded_frames", [])}
    if args.frames:
        raw = read(args.frames)
        rows = raw["frames"] if isinstance(raw, dict) else raw
        frames = [int(r["frame"] if isinstance(r, dict) else r) for r in rows]
        if (
            len(frames) != len(set(frames))
            or set(frames) - set(poses)
            or set(frames) & excluded
        ):
            raise ValueError(
                "Frozen list includes a duplicate, unregistered or excluded frame"
            )
    else:
        frames = select_views(poses, set(poses) - excluded, args.max_views)
    if not frames:
        raise ValueError("No eligible registered camera observations")
    parent = args.output.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    sensor = checked("sensor")
    with tempfile.TemporaryDirectory(dir=parent, prefix=".heavy-rgbd-") as sandbox:
        work = Path(sandbox)
        cam = AlignedSensor(sensor)
        try:
            for f in frames:
                Image.fromarray(cam.color(f)).save(work / f"{f}.png", compress_level=1)
            models = [
                ("general", args.general_model.resolve(), frames, False),
                (
                    "indoor",
                    args.indoor_model.resolve(),
                    frames[::2],
                    args.indoor_precision == "bfloat16",
                ),
            ]

            def infer(job):
                name, model, subset, bf16 = job
                framefile = work / (name + ".json")
                framefile.write_text(
                    json.dumps([{"frame": f, "image": f"{f}.png"} for f in subset])
                )
                command = [
                    args.vision_python,
                    str(Path(__file__).with_name("heavy_rgbd_network.py")),
                    str(model),
                    str(framefile),
                    str(work / name),
                    "--threads",
                    str(args.threads_per_model),
                ]
                if bf16:
                    command.append("--bf16")
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    HIP_VISIBLE_DEVICES="",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                )
                subprocess.run(command, check=True, env=env)

            with ThreadPoolExecutor(max_workers=args.model_workers) as pool:
                list(pool.map(infer, models))
            evidence = {}
            for name, _, subset, _ in models:

                def masks(frame):
                    with np.load(
                        work / name / (str(frame) + ".npz"), allow_pickle=False
                    ) as d:
                        return d["labels"], d["prob"]

                vocab = read(work / name / "model.json")["id2label"]
                measurements = project_ballots(
                    vertices, registered, branches, cam, subset, masks, vocab, classes
                )
                evidence[name] = measurements
            if not np.array_equal(
                evidence["general"]["inverse"], evidence["indoor"]["inverse"]
            ):
                raise ValueError("RGB models used different voxel grids")
            with threadpool_limits(limits=1):
                from heavy_rgbd_anchors import anchored_model

                anchors = (
                    anchored_model(
                        anchor_vertices, classes, native, evidence["general"]
                    )
                    if anchor_vertices is not None
                    else None
                )
                if args.save_fusion_evidence and anchors is None:
                    anchors = anchored_model(
                        vertices, classes, native, evidence["general"]
                    )
                words, owners = review(
                    vertices,
                    classes,
                    native,
                    evidence["general"],
                    evidence["indoor"],
                    vocab,
                    cut,
                    anchors=anchors,
                )
        finally:
            cam.close()
        existing = original["instance_id"] > 0
        if not np.array_equal(
            owners[existing], original["instance_id"][existing]
        ) or not np.all(np.isin(np.unique(owners), np.unique(original["instance_id"]))):
            raise ValueError("Existing instance identity changed")
        changed_words = int(np.sum(words != original["semantic_id"]))
        new_owners = int(np.sum(owners != original["instance_id"]))
        original["semantic_id"] = words
        original["display_semantic_id"] = words
        original["instance_id"] = owners
        stage = work / "product"
        stage.mkdir()
        product = stage / "map_labeled.ply"
        doc.write(product)
        shutil.copyfile(classes_path, stage / "classes.json")
        receipt = dict(
            map_sha256=digest(product),
            base_sha256=base_hash,
            anchor_sha256=digest(args.anchor_map) if args.anchor_map else base_hash,
            classes_sha256=digest(classes_path),
            camera_frames=frames,
            indoor_frames=frames[::2],
            registered_branches=len(branches),
            changed_words=changed_words,
            extended_existing_ids=new_owners,
            model_workers=args.model_workers,
            threads_per_model=args.threads_per_model,
            indoor_precision=args.indoor_precision,
            seconds=time.monotonic() - start,
        )
        if args.save_fusion_evidence:
            measurements = {
                "general": evidence["general"],
                "indoor": evidence["indoor"],
                "anchors": anchors,
            }
            arrays = {
                f"{group}_{key}": value
                for group, items in measurements.items()
                for key, value in items.items()
                if group != "indoor"
                or key not in {"inverse", "occupancy", "xyz", "rgb"}
            }
            packet = stage / "surface_observations.npz"
            np.savez_compressed(packet, **arrays)
            receipt["surface_evidence_sha256"] = digest(packet)
            receipt["surface_sensor_sha256"] = digest(sensor)
            receipt["native_classes_sha256"] = digest(checked("native_classes"))
            receipt["registered_inputs_sha256"] = {
                key: digest(checked(key))
                for key in (
                    "primary_trajectory",
                    "secondary_trajectory",
                    "registered_primary_map",
                )
                if key in cfg
            }
        for name, model, _, _ in models:
            receipt[name + "_model"] = {
                p.name: digest(p)
                for p in model.iterdir()
                if p.name == "config.json"
                or p.name == "preprocessor_config.json"
                or p.name.endswith((".bin", ".safetensors"))
            }
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2))
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output.resolve())
    print(
        f"Wrote {args.output} ({changed_words} word edits, {new_owners} new attachments to existing IDs)."
    )


if __name__ == "__main__":
    main()
