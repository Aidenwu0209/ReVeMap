"""Review an open map with registered .sens observations and native per-frame masks.

Pass a JSON manifest and a fresh output directory. Its file entries use
{"path": "...", "sha256": "..."} relative to the manifest. Required entries are
map, classes, sensor, native_classes, native_masks (FRAMES.json) and relations
(the separate-pair ledger). Each registered_streams entry contains begin, end,
trajectory and optionally registered_geometry. The optional source_map supplies
the pre-consensus IDs on the same geometry. Set measured_count for maps with
appended points and frames to select a fixed subset of the mask ledger.
"""

import argparse
import json
import shutil
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from observed_color_guard import coordinates
from plyfile import PlyData
from registered_mask_association import associate, capture_counts
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses
from run_heavy_rgbd_review import digest, read
from run_segment_graph_review import checked
from threadpoolctl import threadpool_limits


def registered_inputs(config, ref, vertices):
    positions = coordinates(vertices).copy()
    branches = []
    end = 0
    for stream in config["registered_streams"]:
        lo, hi = stream["begin"], stream["end"]
        if not end <= lo < hi <= len(vertices):
            raise ValueError("Invalid registered interval")
        end = hi
        if "registered_geometry" in stream:
            aligned = PlyData.read(ref(stream["registered_geometry"]))["vertex"].data
            if len(aligned) != hi - lo or any(
                not np.array_equal(aligned[k], vertices[k][lo:hi])
                for k in ("red", "green", "blue")
            ):
                raise ValueError("Registered vertex order differs from input map")
            positions[lo:hi] = coordinates(aligned)
        branches.append((lo, hi, estimated_poses(ref(stream["trajectory"]))[0]))
    if not branches or not np.isfinite(positions).all():
        raise ValueError("Expected registered streams with finite coordinates")
    sources = vertices["instance_id"]
    if "source_map" in config:
        base = PlyData.read(ref(config["source_map"]))["vertex"].data
        n = len(vertices)
        if len(base) < n or any(
            not np.array_equal(base[k][:n], vertices[k])
            for k in ("x", "y", "z", "red", "green", "blue", "semantic_id")
        ):
            raise ValueError(
                "The source map differs from the measured geometry or vocabulary"
            )
        sources = base["instance_id"][:n]
    return sources, positions, branches


def run(
    inputs,
    output,
    *,
    protect_devices=True,
    attach_unowned=False,
    frame_workers=2,
    frame_cache=None,
    cache_max_gib=2.0,
):
    if output.exists():
        raise FileExistsError(output)
    config = read(inputs)

    def ref(row):
        return checked(inputs.resolve().parent / row["path"], row["sha256"])

    classes_path = ref(config["classes"])
    classes = read(classes_path)
    native = read(ref(config["native_classes"]))
    doc = PlyData.read(ref(config["map"]), mmap="c")
    vertices = doc["vertex"].data
    n = config.get("measured_count", len(vertices))
    if type(n) is not int or not 0 < n <= len(vertices):
        raise ValueError("Invalid measured point count")
    if not np.array_equal(
        vertices["semantic_id"], vertices["display_semantic_id"]
    ) or not set(map(str, np.unique(vertices["semantic_id"]))).issubset(classes):
        raise ValueError("Map words differ from the displayed vocabulary")
    measured = vertices[:n]
    sources, positions, branches = registered_inputs(config, ref, measured)
    relations = read(ref(config["relations"]))
    ledger = ref(config["native_masks"])
    if (
        relations.get("ledger_sha", config["native_masks"]["sha256"])
        != config["native_masks"]["sha256"]
    ):
        raise ValueError("Pair evidence belongs to a different mask ledger")
    entries = read(ledger)
    records = {int(row["frame_id"]): row for row in entries}
    poses = set().union(*(set(trajectory) for _, _, trajectory in branches))
    allowed = poses.intersection(records).difference(config.get("excluded_frames", []))
    frames = config.get("frames", sorted(allowed))
    if (
        len(records) != len(entries)
        or not frames
        or frames != sorted(set(frames))
        or not set(frames) <= allowed
        or min(frames) < 0
    ):
        raise ValueError("Expected unique registered mask frames in ascending order")

    def load_masks(f):
        path = checked(
            ledger.parent / "frames" / f"{f:06}.npz", records[f]["mask_sha256"]
        )
        with np.load(path, allow_pickle=False) as saved:
            return {
                name: saved[name]
                for name in ("local_instance", "confidence", "semantic")
            }

    with (
        threadpool_limits(1),
        closing(AlignedSensor(ref(config["sensor"]))) as camera,
        ExitStack() as stack,
    ):
        if frames[-1] >= len(camera.color_offsets):
            raise ValueError("Requested frame outside this recording")
        if frame_cache is not None:
            from rgbd_view_cache import FrameCache, RegisteredFrames, create

            root = Path(frame_cache)
            budget = int(cache_max_gib * 2**30)
            identities = {
                "sensor_sha256": config["sensor"]["sha256"],
                "ledger_sha256": config["native_masks"]["sha256"],
            }
            if not root.exists():
                create(
                    root,
                    camera,
                    ledger,
                    frames,
                    sensor_sha256=identities["sensor_sha256"],
                    max_bytes=budget,
                )
            saved = FrameCache(root, **identities)
            if saved.index["bytes"] > budget or not set(frames) <= set(
                map(int, saved.index["frames"])
            ):
                raise ValueError("Cache exceeds budget or lacks required frames")
            camera = RegisteredFrames(camera, saved)
            load_masks = camera.load_masks
        review = None
        if attach_unowned:
            from dense_mask_ownership import OwnershipReview

            review = OwnershipReview(
                measured, classes, positions, branches, camera, frame_workers
            )
            stack.callback(review.close)
        rows = capture_counts(
            measured,
            sources,
            classes,
            native,
            positions,
            branches,
            camera,
            frames,
            load_masks,
            review=review,
        )
        ids, pairs = associate(
            vertices,
            classes,
            rows,
            relations["separate"],
            measured_count=n,
            protect_devices=protect_devices,
        )
        attached = review.finish(measured, ids, pairs) if review is not None else 0
    changed = int((ids != vertices["instance_id"]).sum())
    vertices["instance_id"] = ids
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        directory = Path(stage) / "review"
        directory.mkdir()
        path = directory / "map_labeled.ply"
        doc.write(path)
        shutil.copyfile(classes_path, directory / "classes.json")
        np.savez_compressed(directory / "observations.npz", rows=rows)
        record = {
            "inputs_sha256": digest(inputs),
            "map_sha256": digest(path),
            "classes_sha256": digest(classes_path),
            "frames": frames,
            "pairs": pairs,
            "protect_devices": protect_devices,
            "changed_vertices": changed,
            "attached_vertices": attached,
            "frame_workers": frame_workers if attach_unowned else 0,
        }
        if frame_cache is not None:
            record["frame_index_sha256"] = digest(root / "index.json")
            record["cache_bytes"] = saved.index["bytes"]
        (directory / "receipt.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf8"
        )
        directory.rename(output)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--review-desk-owners",
        action="store_true",
        help="Also review desk and electronic device identities",
    )
    parser.add_argument(
        "--attach-unowned",
        action="store_true",
        help="Use repeated, same-name surface evidence to supply missing IDs",
    )
    parser.add_argument(
        "--frame-workers",
        type=int,
        default=2,
        help="Concurrent dense projections sharing decoded RGB-D frames",
    )
    parser.add_argument(
        "--frame-cache",
        type=Path,
        help="Create or reuse aligned RGB-D frames in this directory",
    )
    parser.add_argument(
        "--cache-max-gib",
        type=float,
        default=2.0,
        help="Limit uncompressed cache files per recording",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.inputs,
                args.output,
                protect_devices=not args.review_desk_owners,
                attach_unowned=args.attach_unowned,
                frame_workers=args.frame_workers,
                frame_cache=args.frame_cache,
                cache_max_gib=args.cache_max_gib,
            )
        )
    )
