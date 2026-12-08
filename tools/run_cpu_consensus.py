"""Apply the strict, CPU-only cross-view check as an optional derived ReVeMap export."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="JSON with paths to the existing map and signed camera evidence",
    )
    parser.add_argument(
        "--tools",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="tools directory of the matching ReVeMap checkout",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for the derived map"
    )
    parser.add_argument(
        "--views", type=int, default=2, help="simultaneous CPU camera workers"
    )
    args = parser.parse_args()
    if args.views < 1:
        parser.error("--views must be positive")
    if args.output.exists():
        parser.error("choose a fresh output directory")
    sys.path.insert(0, str(args.tools.resolve()))
    from observed_color_guard import coordinates
    from observed_semantic_surface import mask_rows
    from retain_witnessed_doors import estimated_poses
    from view_consensus import digest, infer

    cv2.setNumThreads(1)
    cfg = read(args.inputs)

    def path(key):
        return (args.inputs.resolve().parent / Path(cfg[key])).resolve()

    def checked(key):
        target = path(key)
        expected = cfg.get("sha256", {}).get(key)
        if expected and digest(target) != expected:
            raise ValueError(f"Input hash mismatch for {key}")
        return target

    source = checked("map")
    doc = PlyData.read(source, mmap=False)
    v = doc["vertex"].data
    required = {
        "x",
        "y",
        "z",
        "red",
        "green",
        "blue",
        "semantic_id",
        "instance_id",
        "display_semantic_id",
    }
    if not required.issubset(v.dtype.names):
        raise ValueError(
            "The source must contain the displayed open map and instance fields"
        )
    if not np.array_equal(v["semantic_id"], v["display_semantic_id"]):
        raise ValueError("Source open and displayed labels differ")
    clsfile = checked("classes")
    classes = read(clsfile)
    native = read(checked("native_classes"))
    compiled = {int(k) for k in classes}
    if not set(np.unique(v["semantic_id"])).issubset(compiled):
        raise ValueError("A displayed label is absent from the map vocabulary")
    xyz = np.array(coordinates(v), dtype="f4", copy=True)
    registered = xyz
    cut = int(cfg.get("primary_vertices", len(v)))
    if not 0 < cut <= len(v):
        raise ValueError("Invalid primary vertex count")
    if "registered_primary_map" in cfg:
        original = PlyData.read(checked("registered_primary_map"))["vertex"].data
        if len(original) != cut or any(
            not np.array_equal(original[k], v[k][:cut])
            for k in ("red", "green", "blue")
        ):
            raise ValueError("Native primary geometry or order differs")
        registered = xyz.copy()
        registered[:cut] = coordinates(original)
    branches = [(0, cut, estimated_poses(checked("primary_trajectory"))[0])]
    if cut < len(v):
        if "secondary_trajectory" not in cfg:
            raise ValueError("Missing trajectory for the second geometry source")
        branches.append(
            (cut, len(v), estimated_poses(checked("secondary_trajectory"))[0])
        )
    masks = path("native_masks")
    framefile = checked("native_frames")
    if (
        cfg.get("mask_index_sha256")
        and digest(masks / "FRAMES.json") != cfg["mask_index_sha256"]
    ):
        raise ValueError("Mask inventory differs")
    native_rows = mask_rows(masks, framefile)
    archive = {int(row["frame_id"]): row for row in read(framefile)}
    open_rows = {}
    if "detections" in cfg:
        evidence = checked("detections")
        for row in read(evidence)["frames"]:
            if not row["count"]:
                continue
            f = int(row["frame_id"])
            if f in archive and archive[f]["color_sha256"] != row["rgb_sha256"]:
                raise ValueError("Paired evidence differs in RGB")
            open_rows.setdefault(f, []).append((evidence.parent / row["file"], row))
    exc = {int(i) for i in cfg.get("excluded_frames", [])}
    available = sorted(
        ({int(row["frame_id"]) for row in native_rows} | set(open_rows)) - exc
    )
    if len(available) > 110:
        keep = {
            available[i] for i in np.linspace(0, len(available) - 1, 110, dtype=int)
        }
        exc.update(set(available) - keep)
    parent = args.output.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".cpu-vote-") as tmp:
        stage = Path(tmp) / "product"
        stage.mkdir()
        with threadpool_limits(limits=1):
            naive, strict, stats = infer(
                v,
                xyz,
                registered,
                branches,
                classes,
                native,
                checked("sensor"),
                masks,
                native_rows,
                open_rows,
                exc,
                workers=args.views,
            )
        j, p = strict
        stride = max(compiled) + 1
        word = p % stride
        owner = p // stride
        unique_before = set(np.unique(v["instance_id"]))
        if not set(owner).issubset(unique_before) or not set(word).issubset(compiled):
            raise ValueError("Unexpected owner or word")
        majority_index, majority_tag = naive
        np.savez_compressed(
            stage / "review-proposals.npz",
            vertex=majority_index,
            old_id=v["instance_id"][majority_index],
            old_semantic_id=v["semantic_id"][majority_index],
            proposed_id=majority_tag // stride,
            proposed_semantic_id=majority_tag % stride,
            applied=np.isin(majority_index, j),
        )
        v["semantic_id"][j] = word
        v["display_semantic_id"][j] = word
        v["instance_id"][j] = owner
        doc.write(stage / "map_labeled.ply")
        shutil.copyfile(clsfile, stage / "classes.json")
        info = {
            "policy": "strict RGB-D cross-view consensus",
            "source_sha256": digest(source),
            "source_classes_sha256": digest(clsfile),
            "map_sha256": digest(stage / "map_labeled.ply"),
            "input_manifest_sha256": digest(args.inputs),
            "policy_sha256": digest(Path(__file__).with_name("view_consensus.py")),
            "output_classes_sha256": digest(stage / "classes.json"),
            "vertices": len(v),
            "applied": len(j),
            "review_candidates": len(majority_index),
            "stats": stats,
        }
        (stage / "receipt.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8"
        )
        stage.rename(args.output.resolve())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
