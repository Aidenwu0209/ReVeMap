"""Rebind object fragments on an open map from measured RGB-D masks.

Usage: python tools/run_track_binding.py manifest.json new_output [--review-rgbd]

For combined review, supply original selected poses and omit pose_update.
The command estimates corrections, refines masks and writes a fresh PLY.

Use the map, classes, ledger, sensor, native_classes, registration and
measured_count fields of run_object_depth_fusion.py. The registration NPZ
must provide registered (primary points), frames, poses, other_frames and
other_poses. Optionally supply a hash-pinned pose_update NPZ with frames,
original, poses and accepted. Only independent primary corrections are used.

Use the original scene directory name for the output when replaying memory.
The publication carries only verified names and original trajectories from
a completed result.json next to the source PLY. Review pose updates are
separate from the source trajectories.
"""

import argparse
import hashlib
import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from multiview_track_binding import apply_links, collect
from plyfile import PlyData, PlyElement
from render_observed_camera import AlignedSensor, digest
from rgbd_view_cache import _decode
from threadpoolctl import threadpool_limits
from track_geometry import review


def _carry_evidence(source, stage, inputs, outputs):
    """Keep point-indexed names and original poses, never instance-derived data."""
    root = source.resolve().parent
    record = root / "result.json"
    if not record.is_file() or not record.resolve().is_relative_to(root):
        return
    raw = record.read_bytes()
    try:
        parent = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError):
        return  # A standalone PLY may share a directory with unrelated files.
    if not isinstance(parent, dict) or parent.get("status") != "completed":
        return
    pinned = parent.get("outputs")
    if (
        not isinstance(pinned, dict)
        or pinned.get("map_labeled.ply") != inputs["map"]
        or pinned.get("classes.json") != inputs["classes"]
    ):
        return
    provenance = parent.get("inputs", {})
    if not isinstance(provenance, dict):
        return
    if provenance.get("sensor", inputs["sensor"]) != inputs["sensor"]:
        raise ValueError("Source map and review use different sensors")
    inputs["source_result"] = hashlib.sha256(raw).hexdigest()
    for name in (
        "grounded_names.json",
        "grounded_name_regions.npz",
        "observations/primary_trajectory.json",
        "observations/secondary_trajectory.json",
    ):
        if name == "grounded_name_regions.npz" and "grounded_names.json" not in outputs:
            continue
        path = root / name
        if not pinned.get(name) or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Evidence outside source directory: {name}")
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if digest(target) != pinned[name]:
            raise ValueError(f"Incorrect {name} checksum")
        outputs[name] = pinned[name]


def _track(frames, poses):
    keys = list(map(int, frames))
    if keys != sorted(set(keys)) or any(f < 0 for f in keys):
        raise ValueError("Unsorted, duplicated or negative frame")
    for pose in poses:
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
        ):
            raise ValueError("Invalid camera pose")
    return dict(zip(keys, poses, strict=True))


def updated(poses, patch):
    proposed = _track(patch["frames"], patch["poses"])
    old = _track(patch["frames"], patch["original"])
    flags = patch["accepted"]
    if poses.keys() != proposed.keys() or flags.shape != (len(poses),):
        raise ValueError("Unexpected correction frame IDs")
    for (f, pose), accepted in zip(proposed.items(), flags, strict=True):
        if not np.allclose(poses[f], old[f]) or (
            not accepted and not np.array_equal(old[f], pose)
        ):
            raise ValueError("Stale input or modified rejected pose")
    return proposed


def associate(
    v, classes, n, registered, poses, second, native, sensor, reader, *, relative=True
):
    cut = len(registered)
    if (
        not 0 < cut <= n <= len(v)
        or registered.shape != (cut, 3)
        or not np.isfinite(registered).all()
    ):
        raise ValueError("Inconsistent geometry registration")
    if not poses or not set(second) <= poses.keys():
        raise ValueError("No primary trajectory for selected views")
    if not set(np.unique(v["semantic_id"])) <= {int(k) for k in classes}:
        raise ValueError("Inconsistent class dictionary")
    branches = [(0, cut, poses)]
    if second and cut < n:
        branches.append((cut, n, second))
    xyz = np.column_stack([v[k][:n] for k in "xyz"])
    xyz[:cut] = registered
    with threadpool_limits(1):
        edges = collect(
            v, classes, xyz, branches, sensor, reader, sorted(poses), native
        )
        # A single selected trajectory can be replayed without loading its
        # alternate. Agreement metadata is available only in the paired run.
        policy = "relative" if relative else "corrected"
        links, rejected = review(v, classes, native, [], edges, policy)
        for r in links + rejected:
            r.pop("paired")
        result = apply_links(v, classes, links)
    changed = np.flatnonzero(result != v["instance_id"]).astype("i4")
    if np.any(v["grounded_name_id"][changed] > 0):
        raise ValueError("Changed a grounded object")
    return result, {
        "links": links,
        "rejected": rejected,
        "observed_pairs": len(edges),
        "frame_count": len(poses),
        "changed": len(changed),
        "relative": relative,
    }


def run(manifest, output, *, relative=True, full=False):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(manifest.read_bytes())
    inputs = {}

    def ref(field):
        entry = cfg[field]
        src = manifest.resolve().parent / entry["path"]
        if digest(src) != entry["sha256"]:
            raise ValueError(f"Incorrect {field} checksum")
        inputs[field] = entry["sha256"]
        return src

    map_path = ref("map")
    source = PlyData.read(map_path, mmap="r")
    if len(source.elements) != 1:
        raise ValueError("Expected a point map")
    v = source["vertex"].data
    n = int(cfg["measured_count"])
    cls = ref("classes")
    classes = json.loads(cls.read_bytes())
    ledger = ref("ledger")
    entries = json.loads(ledger.read_bytes())
    rows = {int(r["frame_id"]): r for r in entries}
    native = json.loads(ref("native_classes").read_bytes())
    sensor = ref("sensor")
    with np.load(ref("registration"), allow_pickle=False) as data:
        poses = _track(data["frames"], data["poses"])
        second = _track(data["other_frames"], data["other_poses"])
        registered = data["registered"]
    if len(rows) != len(entries) or not set(poses) <= rows.keys():
        raise ValueError("Duplicate or missing mask records")
    if full and ("pose_update" in cfg or not relative):
        raise ValueError(
            "Full review requires original poses and the relative geometry check"
        )
    if "pose_update" in cfg:
        with np.load(ref("pose_update"), allow_pickle=False) as update:
            poses = updated(poses, update)
    with closing(AlignedSensor(sensor)) as cam:

        class Reader:
            def read(self, f):
                return _decode(cam, ledger, rows[f])

        if full:
            from functools import lru_cache

            from review_rgbd_frontend import review_scene

            cut = len(registered)
            if (
                not 0 < cut <= n <= len(v)
                or registered.shape != (cut, 3)
                or not np.isfinite(registered).all()
                or not set(second) <= poses.keys()
            ):
                raise ValueError("Invalid registration")
            branches = [(0, cut, poses)]
            if second and cut < n:
                branches.append((cut, n, second))
            pos = np.column_stack([v[k][:n] for k in "xyz"])
            pos[:cut] = registered
            reader = Reader()
            reader.read = lru_cache(maxsize=64)(reader.read)
            with threadpool_limits(1):
                out, corrections, stats = review_scene(
                    v, classes, pos, branches, sensor, reader, sorted(poses), native
                )
            reader.read.cache_clear()
            owners = out["instance_id"]
        else:
            owners, stats = associate(
                v,
                classes,
                n,
                registered,
                poses,
                second,
                native,
                sensor,
                Reader(),
                relative=relative,
            )
            out = v.copy()
            out["instance_id"] = owners
    changed = np.flatnonzero(
        (owners != v["instance_id"]) | (out["semantic_id"] != v["semantic_id"])
    ).astype("i4")
    stats.update(changed=len(changed), frame_count=len(poses), combined=full)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        p = Path(temp) / "result"
        p.mkdir()
        PlyData([PlyElement.describe(out, "vertex")]).write(str(p / "map_labeled.ply"))
        shutil.copyfile(cls, p / "classes.json")
        np.savez_compressed(
            p / "changes.npz",
            index=changed,
            instance_id=owners[changed],
            old=v["instance_id"][changed],
            semantic_id=out["semantic_id"][changed],
            old_word=v["semantic_id"][changed],
        )
        if full:
            fs = sorted(corrections)
            np.savez_compressed(
                p / "primary_poses.npz",
                frames=fs,
                poses=[corrections[f] for f in fs],
                original=[poses[f] for f in fs],
                accepted=[stats["pose_checks"][f]["accepted"] for f in fs],
            )
            stats["poses_sha256"] = digest(p / "primary_poses.npz")
        stats.update(
            manifest_sha256=digest(manifest),
            map_sha256=digest(p / "map_labeled.ply"),
            delta_sha256=digest(p / "changes.npz"),
            pose_update="pose_update" in cfg,
        )
        (p / "receipt.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
        outputs = {
            "map_labeled.ply": stats["map_sha256"],
            "classes.json": digest(p / "classes.json"),
            "changes.npz": stats["delta_sha256"],
            "receipt.json": digest(p / "receipt.json"),
        }
        if full:
            outputs["primary_poses.npz"] = stats["poses_sha256"]
        if outputs["classes.json"] != inputs["classes"]:
            raise ValueError("Class dictionary changed during review")
        _carry_evidence(map_path, p, inputs, outputs)
        publication = {
            "status": "completed",
            "display": {"policy": "observed"},
            "primary_vertices": len(registered),
            "appended_measured_vertices": n - len(registered),
            "map_vertices": len(v),
            "inputs": inputs,
            "outputs": outputs,
        }
        (p / "result.json").write_text(
            json.dumps(publication, indent=2), encoding="utf8"
        )
        p.rename(output)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fixed-thickness",
        action="store_true",
        help="Use only the absolute thickness test for parallel faces",
    )
    parser.add_argument(
        "--review-rgbd",
        action="store_true",
        help="Run verified primary poses, mask refinement and multi-view binding together",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.manifest,
                args.output,
                relative=not args.fixed_thickness,
                full=args.review_rgbd,
            )
        )
    )
