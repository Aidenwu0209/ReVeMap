"""Build graph-only region endpoints from repeated mask and measured-depth observations."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from render_observed_camera import AlignedSensor, digest, read


def pose_index(path):
    rows = read(path)["poses"]
    return {r["frame_id"]: np.asarray(r["T_world_camera_m"]).reshape(4, 4) for r in rows if r["valid"]}


def voxel_keys(xyz):
    grid = np.floor(xyz / .04).astype(np.int64)
    shift = grid.min(axis=0)
    shape = grid.max(axis=0) - shift + 1
    return np.ravel_multi_index((grid-shift).T, tuple(shape)), shape


def measured_cells(sensor, frame, poses, trees, cut, keys, instance):
    z = sensor.depth(frame)[::4, ::4].astype("f4") * .001
    v, u = np.where((z > .18) & (z < 10))
    depth = z[v, u]
    v, u = v * 4, u * 4
    k = sensor.k
    camera = np.column_stack(((u-k[0, 2])*depth/k[0, 0], (v-k[1, 2])*depth/k[1, 1], depth))
    best_dist = np.full(len(camera), .055)
    best_row = np.full(len(camera), -1)
    for pose, tree, offset in zip(poses, trees, (0, cut)):
        world = camera @ pose[:3, :3].T + pose[:3, 3]
        dist, row = tree.query(world, distance_upper_bound=.055)
        take = dist < best_dist
        best_row[take] = row[take] + offset
        best_dist[take] = dist[take]
    keep = best_row >= 0
    row = best_row[keep]
    return v[keep], u[keep], keys[row], instance[row]


def tracks_for_frame(tracks, masks, frame, v, u, voxels, ids, sensor):
    shape = tuple(masks["shape"].tolist())
    if shape != sensor.shape:
        raise ValueError("Detector masks must use the exported depth-resolution image grid")
    import cv2
    for packed, term, score in zip(masks["masks"], masks["terms"], masks["scores"]):
        if float(score) < .55:
            continue
        mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape)
        if not sensor.aligned:
            mask = cv2.remap(mask, sensor.mask_x, sensor.mask_y, cv2.INTER_NEAREST)
        interior = cv2.erode(mask, np.ones((3, 3), np.uint8))[v, u] > 0
        if interior.sum() < 12 or np.mean(ids[interior] == 0) < .55:
            continue
        present = set(np.unique(voxels[interior & (ids == 0)]).tolist())
        if len(present) < 8:
            continue
        term = str(term).strip().lower()
        same = tracks.setdefault(term, [])
        scored = [(len(present & t["recent"]) / min(len(present), len(t["recent"])), i)
                  for i, t in enumerate(same) if len(present & t["recent"]) >= 5]
        if scored and max(scored)[0] >= .25:
            t = same[max(scored)[1]]
        else:
            t = {"recent": set(), "counts": {}, "frames": [], "score": []}
            same.append(t)
        # One frame can contain overlapping masks with the same detector term.
        if t["frames"] and t["frames"][-1] == frame:
            continue
        t["frames"].append(frame)
        t["score"].append(float(score))
        for key in present:
            t["counts"][key] = t["counts"].get(key, 0) + 1
        t["recent"] = present


def make_regions(vertex, cut, sensor_path, primary, secondary, detection_dir, destination, map_hash, *, report=None):
    xyz = np.column_stack([vertex[k] for k in "xyz"])
    inst = vertex["instance_id"]
    keys, grid_shape = voxel_keys(xyz)
    trees = (cKDTree(xyz[:cut]), cKDTree(xyz[cut:]))
    poses = (pose_index(primary), pose_index(secondary))
    archive = read(detection_dir / "detections.json")
    if not all(read(p)["sequence_id"] == archive["scene"] for p in (primary, secondary)):
        raise ValueError("Detector and both estimated trajectories must describe the same scene")
    tracks = {}
    with closing(AlignedSensor(sensor_path)) as sensor:
        for row in sorted(archive["frames"], key=lambda r: r["frame_id"]):
            f = row["frame_id"]
            if not row["count"] or any(f not in table for table in poses):
                continue
            path = (detection_dir / row["file"]).resolve()
            if not path.is_relative_to(detection_dir.resolve()) or digest(path) != row["sha256"]:
                raise ValueError("Detector mask digest mismatch")
            v, u, voxels, ids = measured_cells(sensor, f, [p[f] for p in poses], trees, cut, keys, inst)
            with np.load(path, allow_pickle=False) as masks:
                tracks_for_frame(tracks, masks, f, v, u, voxels, ids, sensor)
    ranked = []
    for term, items in sorted(tracks.items()):
        for t in items:
            core = {k for k, n in t["counts"].items() if n >= 2}
            if len(core) >= 8 and len(t["frames"]) >= 2:
                ranked.append((term, t, core))
    ranked.sort(key=lambda v: (-np.mean(v[1]["score"]), -len(v[1]["frames"]), v[0]))
    unassigned = np.flatnonzero(inst == 0)
    ids, inverse = np.unique(keys[unassigned], return_inverse=True)
    owner = np.zeros(len(ids), "i4")
    regions = []
    for term, t, core in ranked:
        # A repeatedly observed core can support a neighboring cell seen in just
        # one mask. The extension still requires a recorded metric surface ray.
        core_keys = np.fromiter(core, dtype=np.int64)
        extra = np.fromiter((k for k,n in t["counts"].items() if n == 1), dtype=np.int64)
        if len(extra):
            lattice = cKDTree(np.stack(np.unravel_index(core_keys, grid_shape), axis=-1))
            grid = np.stack(np.unravel_index(extra, grid_shape), axis=-1)
            supported = np.isfinite(lattice.query(grid, distance_upper_bound=2.01)[0])
            core_keys = np.concatenate((core_keys, extra[supported]))
        loc = np.searchsorted(ids, core_keys)
        free = loc[owner[loc] == 0]
        if len(free) < 8 or len(free) < .45 * len(loc):
            continue
        rid = len(regions) + 1
        owner[free] = rid
        regions.append(dict(region_id=rid, term=term, frames=t["frames"],
                            mean_mask_score=float(np.mean(t["score"])), occupied_cells=len(free)))
    chosen = owner[inverse] > 0
    metadata = dict(schema="revemap.graph_observation_regions.v1", map_sha256=map_hash,
                    primary_sha256=digest(primary), secondary_sha256=digest(secondary),
                    detector_sha256=digest(detection_dir/"detections.json"), regions=regions)
    np.savez_compressed(destination, index=unassigned[chosen].astype("i4"), region_id=owner[inverse[chosen]],
                        metadata=np.array(json.dumps(metadata)))
    if report is not None:
        report.update(regions=len(regions), points=int(chosen.sum()))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--sensor", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    s = args.scene
    receipt = read(s / "result.json")
    files = ["map_labeled.ply", "observations/primary_trajectory.json", "observations/secondary_trajectory.json"]
    root = s / "observations/supporting_scene_objects"
    if not root.exists():
        root = s / "observations/scene_objects"
    files.append((root/"detections.json").relative_to(s).as_posix())
    for name in files:
        if digest(s/name) != receipt["outputs"][name]:
            raise ValueError("Published file digest mismatch: " + name)
    if receipt["inputs"]["sensor"] != digest(args.sensor):
        raise ValueError("Registered sensor digest mismatch")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    make_regions(PlyData.read(s/files[0])["vertex"].data, receipt["primary_vertices"], args.sensor,
                 s/files[1], s/files[2], root, args.output, receipt["outputs"][files[0]])


def publish_regions(dest, cut, sensor_path):
    """Attach the aligned RGB-D observation index to the *final* point map."""
    observed = dest / "observations"
    primary, secondary = (observed / (k + "_trajectory.json") for k in ("primary", "secondary"))
    detector = next((observed / k for k in ("supporting_scene_objects", "scene_objects")
                     if (observed / k / "detections.json").is_file()), None)
    if detector is None or not all(p.is_file() for p in (primary, secondary)):
        return {"status": "missing_observations"}
    with closing(AlignedSensor(sensor_path)) as stream:
        if not stream.aligned:
            return {"status": "separate_color_depth_grids"}
    vertex = PlyData.read(dest / "map_labeled.ply")["vertex"].data
    if not 0 < cut < len(vertex):
        return {"status": "single_surface"}
    record = {"status": "completed"}
    make_regions(vertex, cut, sensor_path, primary, secondary, detector, observed / "graph_regions.npz",
                 digest(dest / "map_labeled.ply"), report=record)
    return record


if __name__ == "__main__":
    main()
