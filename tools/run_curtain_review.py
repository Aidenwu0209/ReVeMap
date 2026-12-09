"""Propose and verify open-map curtain surfaces directly from a registered RGB-D recording."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from curtain_camera_masks import (
    dense_source,
    history_frames,
    keyed,
    load_json,
    make_semantic_sources,
    save_json,
    verified,
)
from curtain_material import review as review_folds
from curtain_observations import propose
from render_observed_camera import digest
from review_curtain_support import registered_scene
from threadpoolctl import threadpool_limits


def local_file(root, record):
    if isinstance(record, str):
        return root / record
    return verified(root / record["path"], record["sha256"])


def write_patch(folder, vertices, word, source, **extra):
    folder.mkdir(parents=True)
    v = source["v"]
    out = folder / "patch.npz"
    np.savez_compressed(
        out,
        vertex=vertices.astype("i4"),
        semantic_id=np.full(len(vertices), word, dtype=v["semantic_id"].dtype),
        instance_id=v["instance_id"][vertices],
    )
    save_json(
        folder / "receipt.json",
        {
            "scene": source["name"],
            "parent_sha256": source["map_hash"],
            "parent_vocab_sha256": source["vocab_hash"],
            "patch_sha256": digest(out),
            "changes": len(vertices),
            **extra,
        },
    )


def collect_scene(args):
    source = registered_scene(args.inputs, args.base_map, args.classes)
    cfg = source["cfg"]
    root = source["root"]

    def field(key):
        return verified(root / cfg[key], cfg.get("sha256", {}).get(key))

    source["name"] = cfg.get("scene") or cfg.get("name") or args.base_map.stem
    source["sensor"] = field("sensor")
    source["sensor_sha"] = cfg.get("sha256", {}).get("sensor") or digest(
        source["sensor"]
    )
    poses = {}
    for _, _, stream in reversed(source["branches"]):
        poses.update(stream)
    if not poses:
        raise ValueError("The scene needs at least one valid registered camera pose")
    source["poses"] = poses
    source["excluded"] = set(map(int, cfg.get("excluded_frames", [])))
    native = None
    inputs_used = {}
    if cfg.get("native_masks"):
        ledger = field("native_masks")
        classes = field("native_classes")
        native = ledger.parent, keyed(load_json(ledger), "frame_id"), load_json(classes)
        inputs_used.update(native_masks=digest(ledger), native_classes=digest(classes))
    opened = {}
    if cfg.get("open_detections"):
        manifest = field("open_detections")
        rows = keyed(load_json(manifest)["frames"], "frame_id")
        opened = {
            f: (manifest.parent / r["file"], r) for f, r in rows.items() if r["count"]
        }
        inputs_used["open_detections"] = digest(manifest)
    prior = cfg.get("previous_frames")
    source["previous"] = (
        set(map(int, prior))
        if prior is not None
        else (set(opened) | (set(native[1]) if native else set()))
    )
    return source, native, opened, inputs_used


def camera_layers(args, source, stage, inputs_used):
    if args.observations:
        cfg = load_json(args.observations)
        model_root = args.observations.resolve().parent
        if cfg.get("sensor_sha256") and cfg["sensor_sha256"] != source["sensor_sha"]:
            raise ValueError("Camera mask catalog belongs to another sensor")
        refs = [
            (
                local_file(model_root, cfg[k]["receipt"]),
                local_file(model_root, cfg[k]["labels"]),
                k,
            )
            for k in ("general", "indoor", "additional")
        ]
    else:
        views = history_frames(source, args.history_frames, args.max_history)
        if not views:
            raise ValueError(
                "No historical camera view is available outside the reserved frames"
            )
        refs = make_semantic_sources(
            source,
            stage / "camera-models",
            views,
            args.max_additional,
            args.general_model,
            args.indoor_model,
            args.vision_python,
            args.threads,
            args.indoor_bf16,
        )
    layers = [
        dense_source(file, vocab, k, source["cfg"].get("scene"), source["sensor_sha"])
        for file, vocab, k in refs
    ]
    if set(layers[2][1]) & (set(layers[0][1]) | set(layers[1][1])):
        raise ValueError(
            "The additional cameras overlap the historical image-model observations"
        )
    inputs_used["dense"] = {
        k: {"receipt_sha256": digest(file), "labels_sha256": digest(vocab)}
        for file, vocab, k in refs
    }
    return layers


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.observations and (
        args.general_model is None or args.indoor_model is None
    ):
        raise ValueError(
            "Supply both local checkpoints, or a catalog of raw camera-model outputs"
        )
    if args.observations and (
        args.general_model is not None or args.indoor_model is not None
    ):
        raise ValueError(
            "Choose either checkpoint inference or existing camera-model masks"
        )
    if min(args.threads, args.max_history, args.max_additional) < 1:
        raise ValueError("Threads and camera budgets must be positive")
    source, native, opened, inputs_used = collect_scene(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.output.parent, prefix=".curtain-review-") as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        names = source["names"]
        eligible = np.isin(
            source["v"]["semantic_id"],
            [int(k) for k, v in names.items() if v.strip().casefold() == "door"],
        )
        if "grounded_name_id" in source["v"].dtype.names:
            eligible &= source["v"]["grounded_name_id"] <= 0
        available = eligible.any() and any(
            v.strip().casefold() == "curtain" for v in names.values()
        )
        layers = camera_layers(args, source, stage, inputs_used) if available else []
        with threadpool_limits(limits=1):
            vertices, selected, word, info = propose(source, layers, native, opened)
            write_patch(
                stage / "proposal", vertices, word, source, selected=selected, **info
            )
            folds = np.empty(0, "i4")
            if len(vertices):
                folds, _ = review_folds(
                    source["registered"],
                    source["rgb"],
                    source["branches"],
                    source["sensor"],
                    source["v"]["semantic_id"],
                    vertices,
                    word,
                    selected,
                )
            write_patch(stage / "folds", folds, word, source, selected=selected)
        command = [
            sys.executable,
            str(Path(__file__).with_name("review_curtain_support.py")),
            "--inputs",
            str(args.inputs),
            "--base-map",
            str(args.base_map),
            "--proposal",
            str(stage / "proposal/patch.npz"),
            "--proposal-receipt",
            str(stage / "proposal/receipt.json"),
            "--folds",
            str(stage / "folds/patch.npz"),
            "--fold-receipt",
            str(stage / "folds/receipt.json"),
            "--output-dir",
            str(stage / "physical"),
        ]
        if args.classes:
            command.extend(["--classes", str(args.classes)])
        subprocess.run(
            command,
            check=True,
            env={
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        save_json(
            stage / "observations.json",
            {
                "scene": source["name"],
                "inputs_sha256": digest(args.inputs),
                "sensor_sha256": source["sensor_sha"],
                "excluded_frames": sorted(source["excluded"]),
                "selected": selected,
                "mask_sources": inputs_used,
                "labels_reinferred": bool(available and not args.observations),
                "eligible_ungrounded_door": bool(available),
            },
        )
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="camera/geometry manifest with optional native_masks and open_detections",
    )
    p.add_argument("--base-map", type=Path, required=True)
    p.add_argument("--classes", type=Path)
    p.add_argument("--general-model", type=Path, help="local SegFormer B2 checkpoint")
    p.add_argument(
        "--indoor-model", type=Path, help="local ScanNet SegFormer B4 checkpoint"
    )
    p.add_argument(
        "--observations",
        type=Path,
        help="optional three-model per-camera receipt catalog",
    )
    p.add_argument("--vision-python", type=Path, default=Path(sys.executable))
    p.add_argument(
        "--history-frames",
        type=Path,
        help="optional published camera list for exact reproduction",
    )
    p.add_argument("--max-history", type=int, default=24)
    p.add_argument("--max-additional", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--indoor-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
