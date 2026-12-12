"""Rebuild local surfaces from a registered RGB-D recording and an existing open map."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from heavy_rgbd_camera import view_groups
from object_depth_fusion import reconstruct
from plyfile import PlyData, PlyElement
from render_observed_camera import AlignedSensor, digest
from rgbd_view_cache import _decode
from surface_assignment import patch
from threadpoolctl import threadpool_limits


def recover(
    vertices, classes, n, registered, poses, second, frames, native, camera, reader
):
    if not 6 <= len(registered) <= n <= len(vertices) or registered.shape != (
        len(registered),
        3,
    ):
        raise ValueError("Invalid camera registration")
    if not np.isfinite(registered).all() or not np.array_equal(
        vertices["semantic_id"], vertices["display_semantic_id"]
    ):
        raise ValueError("Check the registered positions and display labels")
    if frames != sorted(set(frames)) or not set(frames) <= poses.keys():
        raise ValueError("Missing poses or duplicate frames")
    for track in (poses, second):
        for pose in track.values():
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("Invalid camera pose")
    groups = view_groups([(0, len(registered), poses)], frames)

    def stream():
        for group, ids in enumerate(groups):
            for f in ids:
                yield group, f, reader(f), poses[f], second.get(f)

    with threadpool_limits(1):
        cloud = reconstruct(
            stream(),
            vertices,
            registered,
            len(registered),
            classes,
            native,
            camera.k,
            camera.color_valid,
        )
        delta = patch(
            vertices[:n], classes, cloud, geometry="extended", labels="preserve_floor"
        )
    result = np.concatenate([vertices, delta["append"]])
    j = delta["index"]
    if np.any(vertices["instance_id"][j] > 0) or np.any(
        vertices["grounded_name_id"][j] > 0
    ):
        raise ValueError("Attempt to replace an existing owner or grounded name")
    result["semantic_id"][j] = result["display_semantic_id"][j] = delta["semantic_id"]
    result["instance_id"][j] = delta["instance_id"]
    if (
        not np.array_equal(
            np.unique(result["semantic_id"]), np.unique(vertices["semantic_id"])
        )
        or not np.isin(np.unique(result["instance_id"]), vertices["instance_id"]).all()
    ):
        raise ValueError("Open vocabulary or instance set changed")
    return (
        result,
        delta,
        {
            "view_groups": len(groups),
            "frames": len(frames),
            "surface_cells": len(cloud.get("word", [])),
            "reassigned": len(j),
            "appended": len(delta["append"]),
        },
    )


def run(manifest, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(manifest.read_bytes())

    def ref(key):
        rec = config[key]
        p = manifest.resolve().parent / rec["path"]
        if digest(p) != rec["sha256"]:
            raise ValueError(f"Incorrect {key} checksum")
        return p

    source = PlyData.read(ref("map"), mmap="r")
    if len(source.elements) != 1:
        raise ValueError("Expected a point map with no faces")
    classes = ref("classes")
    sensor = ref("sensor")
    ledger = ref("ledger")
    entries = json.loads(ledger.read_bytes())
    rows = {int(x["frame_id"]): x for x in entries}
    if len(rows) != len(entries):
        raise ValueError("Duplicate frame entries")
    with np.load(ref("registration"), allow_pickle=False) as z:
        registered = z["registered"]
        poses = dict(zip(map(int, z["frames"]), z["poses"], strict=True))
        second = dict(zip(map(int, z["other_frames"]), z["other_poses"], strict=True))
        frames = list(map(int, z["frames"]))
    if not set(frames) <= rows.keys():
        raise ValueError("Missing mask record")
    native = json.loads(ref("native_classes").read_bytes())
    with closing(AlignedSensor(sensor)) as cam:
        out, delta, stats = recover(
            source["vertex"].data,
            json.loads(classes.read_bytes()),
            config["measured_count"],
            registered,
            poses,
            second,
            frames,
            native,
            cam,
            lambda f: _decode(cam, ledger, rows[f]),
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        p = Path(tmp) / "result"
        p.mkdir()
        PlyData([PlyElement.describe(out, "vertex")]).write(str(p / "map_labeled.ply"))
        shutil.copyfile(classes, p / "classes.json")
        np.savez_compressed(p / "changes.npz", **delta)
        stats.update(
            config=digest(manifest),
            map_sha=digest(p / "map_labeled.ply"),
            delta_sha=digest(p / "changes.npz"),
        )
        (p / "receipt.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
        p.rename(output)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output)))
