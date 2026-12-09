"""Collect additional registered RGB views for an optional CPU surface review."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses
from scipy.spatial.distance import cdist


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(poses, previous, excluded, limit):
    if limit < 1:
        raise ValueError("The camera limit must be positive")
    reserved = {f + j for f in excluded for j in range(-3, 4)}
    pool = sorted(set(poses) - set(previous) - reserved)
    if len(pool) > 1100:
        pool = [pool[i] for i in np.linspace(0, len(pool) - 1, 1100, dtype=int)]
    if not pool:
        return []

    def descriptors(frames):
        matrices = np.stack([poses[f] for f in frames])
        return np.c_[matrices[:, :3, 3] / 0.40, matrices[:, :3, 2] / 0.52]

    available = descriptors(pool)
    prior = sorted(set(poses) & set(previous))
    distance = (
        cdist(available, descriptors(prior), "sqeuclidean").min(1)
        if prior
        else np.ones(len(pool))
    )
    chosen = []
    for _ in range(min(limit, len(pool))):
        index = int(distance.argmax())
        if len(chosen) >= min(18, limit) and distance[index] < 0.035:
            break
        chosen.append(index)
        distance = np.minimum(distance, ((available - available[index]) ** 2).sum(1))
        distance[chosen] = -1.0
    return sorted(pool[index] for index in chosen)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def run(inputs, output, checkpoint, limit, interpreter, threads, bf16):
    if output.exists():
        raise FileExistsError(output)
    if threads < 1:
        raise ValueError("The CPU thread count must be positive")
    cfg = json.loads(inputs.read_bytes())
    root = inputs.resolve().parent
    recorded = {}

    def source(key):
        path = root / cfg[key]
        recorded[key] = digest(path)
        expected = cfg.get("sha256", {}).get(key)
        if expected is not None and recorded[key] != expected:
            raise ValueError(f"Input checksum mismatch for {key}")
        return path

    sensor = source("sensor")
    poses = {}
    for key in ("secondary_trajectory", "primary_trajectory"):
        if key in cfg:
            poses.update(estimated_poses(source(key))[0])
    if not poses:
        raise ValueError("The scene has no valid registered camera poses")
    previous = set(map(int, cfg["previous_frames"]))
    held = set(map(int, cfg["excluded_frames"]))
    frames = select(poses, previous, held, limit)
    weight_files = sorted(
        (*checkpoint.glob("*.bin"), *checkpoint.glob("*.safetensors"))
    )
    if not weight_files:
        raise ValueError("No local checkpoint weights were found")
    weights = {w.name: digest(w) for w in weight_files}
    if cfg.get("weights_sha256", weights) != weights:
        raise ValueError("The checkpoint differs from the input manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "views"
        stage.mkdir()
        cv2.setNumThreads(1)
        camera = AlignedSensor(sensor)
        rows = []
        try:
            for frame in frames:
                rgb = camera.color(frame)
                shape = list(rgb.shape[:2])
                resized = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_AREA)
                name = f"{frame:06d}.png"
                if not cv2.imwrite(
                    str(stage / name),
                    resized[:, :, ::-1],
                    [cv2.IMWRITE_PNG_COMPRESSION, 1],
                ):
                    raise OSError(f"Could not save frame {frame}")
                rows.append(
                    {
                        "frame": frame,
                        "image": name,
                        "source_shape": shape,
                        "sha256": digest(stage / name),
                    }
                )
        finally:
            camera.close()
        catalog = stage / "selected.json"
        write_json(catalog, rows)
        dest = stage / "masks"
        program = Path(__file__).with_name("heavy_rgbd_network.py")
        subprocess.run(
            [
                str(interpreter),
                str(program),
                str(checkpoint),
                str(catalog),
                str(dest),
                "--threads",
                str(threads),
                *(["--bf16"] if bf16 else []),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""},
            check=True,
        )
        masks = [
            {
                "frame": r["frame"],
                "file": f"{r['frame']}.npz",
                "source": r["sha256"],
                "sha": digest(dest / f"{r['frame']}.npz"),
            }
            for r in rows
        ]
        write_json(
            dest / "receipt.json",
            {
                "scene": cfg.get("scene"),
                "device": "CPU",
                "weights": weights,
                "bf16": bf16,
                "inputs": recorded,
                "views": digest(catalog),
                "previous": sorted(previous),
                "excluded": sorted(held),
                "frames": masks,
            },
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--views", type=int, default=42)
    parser.add_argument("--inference-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    run(
        args.inputs,
        args.output,
        args.checkpoint,
        args.views,
        args.inference_python,
        args.threads,
        args.bf16,
    )
