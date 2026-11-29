"""Protect native door surfaces that the refined map reclassified as walls or other furniture."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from observed_color_guard import Sensor, coordinates
from scipy.spatial import cKDTree

PROFILES = {
    "balanced": {
        "frames": 3,
        "share": 0.55,
        "radius": 0.38,
        "slab": 0.12,
        "seed_fraction": 0.04,
    },
    "strict": {
        "frames": 6,
        "share": 0.78,
        "radius": 0.20,
        "slab": 0.085,
        "seed_fraction": 0.10,
    },
}


def is_room_door(text):
    words = re.findall("[a-z]+", str(text).lower())
    if not words or words[-1] not in {"door", "doors"}:
        return False
    disallow = {
        "cabinet",
        "cupboard",
        "refrigerator",
        "fridge",
        "microwave",
        "oven",
        "dishwasher",
        "shower",
        "washing",
        "dryer",
        "appliance",
        "car",
        "window",
        "furniture",
    }
    return not disallow.intersection(words)


def select_crops(rec, code):
    by_frame = defaultdict(list)
    for e in rec["evidence"]:
        if (
            e.get("valid")
            and e.get("executed")
            and e["sam_class_id"] == code
            and e["candidate_instance_id"] == rec["instance_id"]
            and e["projected_instance_share"] >= 0.72
            and e["visible_points"] >= 80
        ):
            by_frame[int(e["frame_id"])].append(e)
    positive = [
        i
        for i, es in sorted(by_frame.items())
        if any(is_room_door(e["label"]) for e in es)
    ]
    if len(positive) < 3 or positive[-1] - positive[0] < 10:
        return None
    total = len(by_frame)
    if len(positive) < 0.55 * total:
        return None
    # Retain distant viewpoints and known distractors, and count a frame at most once per point.
    others = sorted(set(by_frame) - set(positive))
    select = lambda xs, n: (
        [
            xs[i]
            for i in np.unique(
                np.linspace(0, len(xs) - 1, min(len(xs), n)).round().astype(int)
            )
        ]
        if xs
        else []
    )
    chosen = sorted(set(select(positive, 20) + select(others, 7)))
    return len(positive), len(positive) / total, {i: by_frame[i] for i in chosen}


def estimated_poses(trajectory):
    meta = json.loads(Path(trajectory).read_bytes())
    if meta.get("gt_at_inference") or meta["matrix_convention"] != "T_world_camera_m":
        raise ValueError("Require the native estimated camera trajectory")
    poses = {
        int(v["frame_id"]): np.asarray(v["T_world_camera_m"]).reshape(4, 4)
        for v in meta["poses"]
        if v["valid"]
    }
    if not poses:
        return poses, None
    up = np.median([-p[:3, 1] for p in poses.values()], axis=0)
    norm = np.linalg.norm(up)
    return poses, up / norm if np.isfinite(norm) and norm >= 1e-6 else None


def measured_witness(xyz, frames, poses, sensor):
    first = np.full(len(xyz), 2**30, "i4")
    last = np.full(len(xyz), -1, "i4")
    yes = np.zeros(len(xyz), "i2")
    no = np.zeros(len(xyz), "i2")
    for fid, crops in frames.items():
        if fid not in poses:
            continue
        pose = poses[fid]
        cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
        z = cam[:, 2]
        k = sensor.k
        uv = np.rint(
            cam[:, :2] / np.maximum(z[:, None], 0.1) * [k[0, 0], k[1, 1]]
            + [k[0, 2], k[1, 2]]
        ).astype("i4")
        u, v = uv.T
        h, w = sensor.shape
        ix = np.flatnonzero(
            (z > 0.25) & (z < 5) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        )
        if not len(ix):
            continue
        d = sensor.depth(fid)[v[ix], u[ix]] * 0.001
        ix = ix[np.abs(d - z[ix]) <= 0.045 + 0.006 * z[ix]]
        pos = np.zeros(len(ix), bool)
        neg = np.zeros_like(pos)
        for e in crops:
            x0, y0, x1, y1 = np.asarray(e["bbox_rgb"]) * sensor.scale
            # Native crop includes a context margin around the original mask.
            dx, dy = (x1 - x0) * 0.10, (y1 - y0) * 0.10
            inside = (
                (u[ix] >= x0 + dx)
                & (u[ix] < x1 - dx)
                & (v[ix] >= y0 + dy)
                & (v[ix] < y1 - dy)
            )
            if is_room_door(e["label"]):
                pos |= inside
            else:
                neg |= inside
        hit = ix[pos & ~neg]
        yes[hit] += 1
        no[ix[neg]] += 1
        first[hit] = np.minimum(first[hit], fid)
        last[hit] = fid
    return (yes >= 2) & (last - first >= 5) & (yes >= 2 * no + 1)


def door_plane(xyz, seeds, up):
    """Fit the witnessed vertical panel. Distances are in the native map frame in meters."""
    votes = xyz[seeds]
    sample = votes[np.linspace(0, len(votes) - 1, min(1536, len(votes))).astype(int)]
    center = np.median(sample, axis=0)
    q = sample - center
    # Search vertical plane normals in the horizontal plane; angle sign is immaterial.
    h = np.eye(3)[np.argmin(abs(up))]
    h = h - up * (up @ h)
    h /= np.linalg.norm(h)
    t = np.cross(up, h)
    theta = np.linspace(0, np.pi, 72, endpoint=False)
    normals = np.cos(theta[:, None]) * h + np.sin(theta[:, None]) * t
    projected = q @ normals.T
    offsets = np.median(projected, axis=0)
    residual = np.abs(projected - offsets)
    col = int(np.argmin(np.quantile(residual, 0.65, axis=0)))
    n = normals[col]
    # Permit moderate gravity error from handheld trajectories.
    inlier = residual[:, col] < 0.09
    if np.count_nonzero(inlier) >= 64:
        y = sample[inlier]
        _, _, v = np.linalg.svd(y - y.mean(0), full_matrices=False)
        if abs(v[-1] @ up) < 0.40:
            n = v[-1]
    off = np.median(sample @ n)
    dist = np.abs(xyz @ n - off)
    planar = dist[seeds] < 0.12
    if planar.mean() < 0.55:
        return None
    width = np.cross(n, up)
    width /= np.linalg.norm(width)
    near = dist <= 0.12
    xy = xyz[near] @ np.stack([up, width], axis=1)
    extent = np.diff(np.quantile(xy, [0.02, 0.98], axis=0), axis=0)[0]
    if not (0.52 <= extent[0] <= 3.25 and 0.19 <= extent[1] <= 2.7):
        return None
    return dist, extent


def propose(
    native,
    tight,
    native_classes,
    refined_classes,
    records,
    sensor_path,
    trajectory,
    baseline_sem,
):
    n = len(native)
    if len(tight) < n or any(
        not np.array_equal(native[k], tight[k][:n]) for k in ("red", "green", "blue")
    ):
        raise ValueError("Primary map point order differs from the native archive")
    nc = {v: int(k) for k, v in native_classes.items()}
    rc = {v: int(k) for k, v in refined_classes.items()}
    from_ids = (rc["wall"], rc["otherfurniture"])
    native_door = native["semantic_id"] == nc["door"]
    available = native_door & np.isin(baseline_sem[:n], from_ids)
    groups = []
    sensor = None
    try:
        for rec in sorted(records, key=lambda x: x["instance_id"]):
            oid = int(rec["instance_id"])
            if oid <= 0 or rec["semantic_id"] != nc["door"]:
                continue
            support = select_crops(rec, nc["door"])
            if support is None:
                continue
            obj = (native["instance_id"] == oid) & native_door
            if np.count_nonzero(obj & available) < 60:
                continue
            ix = np.flatnonzero(obj)
            if sensor is None:
                poses, up = estimated_poses(trajectory)
                if up is None:
                    return groups
                sensor = Sensor(sensor_path)
            count, ratio, frames = support
            xyz = coordinates(native[ix])
            seed = measured_witness(xyz, frames, poses, sensor)
            if seed.sum() < 60:
                continue
            plane = door_plane(xyz, seed, up)
            if plane is None:
                continue
            residual, extent = plane
            plane_seeds = seed & (residual <= 0.12)
            if plane_seeds.sum() < 60:
                continue
            distance = cKDTree(xyz[plane_seeds]).query(xyz)[0]
            groups.append(
                {
                    "oid": oid,
                    "ix": ix,
                    "frames": count,
                    "ratio": ratio,
                    "extent": extent,
                    "seed_count": int(plane_seeds.sum()),
                    "plane": residual,
                    "distance": distance,
                }
            )
    finally:
        if sensor is not None:
            sensor.close()
    return groups


def apply_proposals(
    native,
    tight,
    native_classes,
    refined_classes,
    base_sem,
    base_inst,
    proposals,
    profile,
):
    param = PROFILES[profile]
    nc = {v: int(k) for k, v in native_classes.items()}
    rc = {v: int(k) for k, v in refined_classes.items()}
    door, wall, furniture = rc["door"], rc["wall"], rc["otherfurniture"]
    n = len(native)
    changed = np.zeros(len(tight), "i4")
    next_id = int(base_inst.max()) + 1
    furniture_ids = {}
    history = []
    for obj in proposals:
        ix = obj["ix"]
        if (
            obj["frames"] < param["frames"]
            or obj["ratio"] < param["share"]
            or obj["seed_count"] < param["seed_fraction"] * len(ix)
        ):
            continue
        panel = (obj["plane"] <= param["slab"]) & (obj["distance"] <= param["radius"])
        add = ix[panel & np.isin(base_sem[ix], [wall, furniture])]
        if len(add) < 60:
            continue
        # Reuse the refined door if the same native object overlaps it at the panel.
        same = ix[panel & (base_sem[ix] == door) & (base_inst[ix] > 0)]
        votes = Counter(map(int, base_inst[same]))
        tag = None
        if votes:
            winner, hits = votes.most_common(1)[0]
            if hits >= max(40, 0.65 * len(same)):
                tag = winner
        # Adjacent leaves that the refined model fused into one furniture instance
        # share a new door ID only when their measured panel surfaces meet.
        f = add[base_sem[add] == furniture]
        parent = None
        if len(f) >= 0.60 * len(add):
            modes = Counter(map(int, base_inst[f][base_inst[f] > 0]))
            if modes:
                donor, amount = modes.most_common(1)[0]
                if amount >= 0.75 * len(f):
                    parent = donor
        if tag is None and parent in furniture_ids:
            samples = coordinates(tight[add[:: max(1, len(add) // 768)]])
            for other, tree in furniture_ids[parent]:
                if tree.query(samples)[0].min() < 0.18:
                    tag = other
                    break
        allocated = tag is None
        if allocated:
            tag = next_id
            next_id += 1
        if parent is not None:
            tree = cKDTree(coordinates(tight[add[:: max(1, len(add) // 1536)]]))
            furniture_ids.setdefault(parent, []).append((tag, tree))
        changed[add] = tag
        history.append(
            {
                "native_id": int(obj["oid"]),
                "output_id": tag,
                "new": allocated,
                "frames": obj["frames"],
                "positive_share": float(obj["ratio"]),
                "direct_points": obj["seed_count"],
                "height_width_m": obj["extent"].tolist(),
                "restored_primary": len(add),
            }
        )
    # Only extend to previously unassigned native door points or measured additions.
    # All three nearest primary samples must have been restored to this same door.
    if history:
        orphan = np.flatnonzero(
            (native["semantic_id"] == nc["door"])
            & (native["instance_id"] <= 0)
            & np.isin(base_sem[:n], [wall, furniture])
        )
        extra = np.flatnonzero(np.isin(base_sem[n:], [wall, furniture])) + n
        dest = np.r_[orphan, extra]
        supported = np.flatnonzero(changed[:n] > 0)
        if len(dest):
            query = coordinates(tight[dest])
            near = (
                cKDTree(coordinates(tight[supported])).query(
                    query, distance_upper_bound=0.08
                )[0]
                < 0.08
            )
            use = dest[near]
            if len(use):
                # Exclude an orphan's own point from the local primary support lookup.
                primary = np.flatnonzero(~np.isin(np.arange(n), orphan))
                d, j = cKDTree(coordinates(tight[primary])).query(
                    coordinates(tight[use]), k=3, workers=1
                )
                neighbors = primary[j]
                ids = changed[neighbors]
                equal = np.all(ids == ids[:, 0, None], axis=1) & (ids[:, 0] > 0)
                close = (d[:, -1] <= 0.08) & np.all(
                    base_sem[neighbors] == base_sem[use, None], axis=1
                )
                color = lambda v: np.column_stack(
                    [v[k] for k in ("red", "green", "blue")]
                ).astype("i2")
                match = (
                    np.max(
                        np.abs(color(tight[use]) - color(tight[neighbors[:, 0]])),
                        axis=1,
                    )
                    <= 24
                )
                keep = equal & close & match
                changed[use[keep]] = ids[keep, 0]
    idx = np.flatnonzero(changed).astype("i4")
    return idx, np.full(len(idx), door, "u1"), changed[idx], history
