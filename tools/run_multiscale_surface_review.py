"""Generate a sparse open-map patch from two disjoint sets of registered frames.

Pass a JSON manifest and a new output directory. Each file is referenced by
{"path": "...", "sha256": "..."} relative to the manifest. Required inputs
are map (PLY), classes, geometry (inverse and xyz for the 4 cm measured grid),
anchors (floor_plane and wall_plane on that grid), fresh (term, votes, share
from the second frame set), frames and fresh_frames (two lists of IDs).
For a map containing appended geometry, also set measured_count.

Provide masks (sparse pairs, votes and seen from the first frame set), or
provide sensor, native_masks, native_classes and registered_streams in the
format of run_registered_mask_association.py to regenerate the proposals.
The resulting changes.npz indexes only measured vertices in the source PLY.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from multiscale_surface_review import capture, propose
from plyfile import PlyData
from run_heavy_rgbd_review import digest, read
from run_segment_graph_review import checked
from threadpoolctl import threadpool_limits


def _frames(config):
    first, second = config["frames"], config["fresh_frames"]
    for ids in (first, second):
        if (
            not ids
            or not all(type(x) is int and x >= 0 for x in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(
                "Expected distinct non-negative frame IDs in both camera banks"
            )
    if set(first).intersection(second):
        raise ValueError("The two camera banks share frames")
    return sorted(first)


def _capture_raw(config, ref, frames, points, classes):
    from render_observed_camera import AlignedSensor
    from run_registered_mask_association import registered_inputs

    _, positions, branches = registered_inputs(config, ref, points)
    ledger = ref(config["native_masks"])
    rows = read(ledger)
    records = {int(row["frame_id"]): row for row in rows}
    available = set().union(*(set(poses) for _, _, poses in branches))
    if len(records) != len(rows) or not set(frames) <= available.intersection(records):
        raise ValueError(
            "Expected distinct registered frames in the native mask ledger"
        )

    def load_masks(f):
        path = checked(
            ledger.parent / "frames" / f"{f:06d}.npz", records[f]["mask_sha256"]
        )
        with np.load(path, allow_pickle=False) as data:
            return {
                key: data[key] for key in ("semantic", "confidence", "local_instance")
            }

    native = read(ref(config["native_classes"]))
    with closing(AlignedSensor(ref(config["sensor"]))) as camera:
        if frames[-1] >= len(camera.color_offsets):
            raise ValueError("Frame outside the requested recording")
        return capture(
            points, classes, native, positions, branches, camera, frames, load_masks
        )


def run(inputs, output):
    inputs, output = Path(inputs), Path(output)
    if output.exists():
        raise FileExistsError(output)
    config = read(inputs)
    frames = _frames(config)

    def ref(row):
        return checked(inputs.resolve().parent / row["path"], row["sha256"])

    def arrays(name, *keys):
        with np.load(ref(config[name]), allow_pickle=False) as z:
            return {k: z[k] for k in keys}

    vertices = PlyData.read(ref(config["map"]), mmap="c")["vertex"].data
    n = config.get("measured_count", len(vertices))
    if type(n) is not int or not 0 < n <= len(vertices):
        raise ValueError("Invalid measured prefix")
    points = vertices[:n]
    classes = read(ref(config["classes"]))
    if not set(map(str, np.unique(points["semantic_id"]))) <= classes.keys():
        raise ValueError("Missing words in the input vocabulary")
    if "display_semantic_id" in points.dtype.names and not np.array_equal(
        points["semantic_id"], points["display_semantic_id"]
    ):
        raise ValueError("Displayed and stored names must agree before surface review")
    grid = arrays("geometry", "inverse", "xyz")
    anchors = arrays("anchors", "wall_plane", "floor_plane")
    if any(
        a.shape != (len(grid["xyz"]),) or a.dtype.kind != "b" for a in anchors.values()
    ):
        raise ValueError("Structural anchors do not match the measured grid")
    grid["plane"] = anchors["wall_plane"] | anchors["floor_plane"]
    fresh = arrays("fresh", "votes", "term", "share")

    with threadpool_limits(1):
        masks = (
            arrays("masks", "pairs", "votes", "seen")
            if "masks" in config
            else _capture_raw(config, ref, frames, points, classes)
        )
        j, i, w = propose(points, classes, grid, masks, fresh).T

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "patch"
        stage.mkdir()
        path = stage / "changes.npz"
        np.savez_compressed(
            path, index=j, instance_id=i, semantic_id=w, old=points["semantic_id"][j]
        )
        receipt = {
            "manifest_sha256": digest(inputs),
            "map_sha256": config["map"]["sha256"],
            "patch_sha256": digest(path),
            "measured_count": n,
            "candidates": len(masks["pairs"]),
            "changed": len(j),
            "frames": len(frames),
            "fresh_frames": len(config["fresh_frames"]),
        }
        (stage / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf8"
        )
        stage.rename(output)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output)))
