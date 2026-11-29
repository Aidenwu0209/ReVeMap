"""Unify refined door IDs corroborated as fragments of one native, observed door."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from observed_color_guard import Sensor, coordinates
from retain_witnessed_doors import is_room_door, select_crops
from scipy.spatial import cKDTree

PARAMETERS = {
    "min_parent_points": 64,
    "parent_share": 0.55,
    "parent_door_share": 0.72,
    "min_positive_frames": 4,
    "min_positive_share": 0.65,
    "contact_m": 0.10,
    "contact_fraction": 0.06,
    "max_panel_thickness_m": 0.19,
    "max_width_m": 1.40,
    "min_overlap": 0.20,
    "max_strip_width_m": 0.32,
    "frame_min_fraction": 0.08,
    "frame_min_count": 12,
    "shared_frames": 3,
    "min_frame_span": 10,
}


def sample(points, limit):
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit).astype(int)]


def joint_geometry(x, y, up, p):
    """Test a narrow single planar opening and exclude adjacent full-width leaves."""
    pair = np.vstack((sample(x, 768), sample(y, 768)))
    origin = np.median(pair, axis=0)
    _, _, axes = np.linalg.svd(pair - origin, full_matrices=False)
    normal = axes[-1]
    width = np.cross(normal, up)
    width /= max(float(np.linalg.norm(width)), 1e-8)
    basis = np.column_stack((up, width, normal))
    a, b = [(z - origin) @ basis for z in (x, y)]
    q = np.quantile(np.vstack((a, b)), [0.03, 0.97], axis=0)
    h, w, outer_t = q[1] - q[0]
    # Occlusion boundaries can contain wall-depth outliers. Keep limits on both the
    # central surface and the full patch to prevent bridging widely separated leaves.
    t = np.diff(np.quantile(np.r_[a[:, 2], b[:, 2]], [0.1, 0.9]))[0]
    extent = {
        "height_m": float(h),
        "width_m": float(w),
        "thickness_m": float(t),
        "outer_thickness_m": float(outer_t),
    }
    if (
        abs(normal @ up) > 0.40
        or t > p["max_panel_thickness_m"]
        or outer_t > 0.34
        or w > p["max_width_m"]
        or w < 0.15
        or h < 0.40
        or h > 3.0
    ):
        return False, extent
    ia, ib = [np.quantile(z[:, :2], [0.03, 0.97], axis=0) for z in (a, b)]
    overlap = np.maximum(0, np.minimum(ia[1], ib[1]) - np.maximum(ia[0], ib[0]))
    size = np.minimum(ia[1] - ia[0], ib[1] - ib[0])
    ov = overlap / np.maximum(size, 0.015)
    # Two touching but full-width, side-by-side leaves are separate physical instances.
    contiguous_axes = ov[0] >= p["min_overlap"] and ov[1] >= p["min_overlap"]
    vertical_split = ov[1] >= 0.58 and size[0] < 0.65 * h
    strip = size[1] < p["max_strip_width_m"] and ov[0] >= 0.55 and size[1] < 0.42 * w
    a2, b2 = (x, y) if len(x) <= len(y) else (y, x)
    d = cKDTree(b2).query(a2)[0]
    close = float(np.mean(d <= p["contact_m"]))
    extent.update(
        height_overlap=float(ov[0]), width_overlap=float(ov[1]), contact_fraction=close
    )
    return bool(
        (contiguous_axes or vertical_split or strip) and close >= p["contact_fraction"]
    ), extent


def positive_pixels(x, pose, sensor, frame):
    cam = (x - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    k = sensor.k
    uv = np.rint(
        cam[:, :2] / np.maximum(z[:, None], 0.1) * [k[0, 0], k[1, 1]]
        + [k[0, 2], k[1, 2]]
    ).astype("i4")
    u, v = uv.T
    h, w = sensor.shape
    i = np.flatnonzero((z > 0.25) & (z < 5.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    if len(i):
        measured = sensor.depth(frame)[v[i], u[i]] * 0.001
        i = i[(measured > 0) & (np.abs(measured - z[i]) <= 0.045 + 0.006 * z[i])]
    return uv[i]


def pixels_in_crop(uv, crop, scale):
    x0, y0, x1, y1 = np.asarray(crop["bbox_rgb"]) * scale
    dx, dy = 0.10 * (x1 - x0), 0.10 * (y1 - y0)
    u, v = uv.T
    return int(((u >= x0 + dx) & (u < x1 - dx) & (v >= y0 + dy) & (v < y1 - dy)).sum())


def covisible(x, y, frames, poses, sensor, p):
    """Require both refined surfaces inside the same named original detection in one frame."""
    a, b = sample(x, 500), sample(y, 500)
    ma, mb = [
        max(p["frame_min_count"], p["frame_min_fraction"] * len(z)) for z in (a, b)
    ]
    ids = []
    matches = []
    for f, crops in sorted(frames.items()):
        if f not in poses:
            continue
        uv_a, uv_b = [positive_pixels(z, poses[f], sensor, f) for z in (a, b)]
        if len(uv_a) < ma or len(uv_b) < mb:
            continue
        positive = []
        negative = False
        for c in crops:
            ca, cb = [pixels_in_crop(uv, c, sensor.scale) for uv in (uv_a, uv_b)]
            if is_room_door(c["label"]):
                if ca >= ma and cb >= mb:
                    positive.append(
                        {
                            "frame": int(f),
                            "mask_id": int(c["mask_id"]),
                            "in_crop_a": ca,
                            "in_crop_b": cb,
                        }
                    )
            elif ca >= ma or cb >= mb:
                negative = True
        if positive and not negative:
            ids.append(f)
            matches.extend(positive)
    ok = len(ids) >= p["shared_frames"] and ids[-1] - ids[0] >= p["min_frame_span"]
    return bool(ok), ids, matches


def merge_door_fragments(
    native,
    tight,
    native_classes,
    refined_classes,
    records,
    trajectory,
    sensor_path,
    base_sem,
    base_inst,
    current_sem,
    current_inst,
):
    """Return changed point indices, replacement IDs and per-pair evidence; never modify input arrays."""
    p = PARAMETERS
    n = len(native)
    m = len(tight)
    nc = {v: int(k) for k, v in native_classes.items()}
    rc = {v: int(k) for k, v in refined_classes.items()}
    assert n <= m and all(
        len(a) == m for a in [base_sem, base_inst, current_sem, current_inst]
    )
    if any(
        not np.array_equal(native[k], tight[k][:n]) for k in ["red", "green", "blue"]
    ):
        raise ValueError("The native and refined primary point order must match")
    did = rc["door"]
    current = (current_sem == did) & (current_inst > 0)
    seen = (native["semantic_id"] == nc["door"]) & (native["instance_id"] > 0)
    old_count = Counter(base_inst[(base_sem == did) & (base_inst > 0)].tolist())
    to_check = {}
    rm = {r["instance_id"]: r for r in records if r["semantic_id"] == nc["door"]}
    for output_id in np.unique(current_inst[:n][current[:n]]):
        ix = np.flatnonzero(current[:n] & (current_inst[:n] == output_id))
        owners = native["instance_id"][ix[seen[ix]]]
        if len(owners) < p["min_parent_points"]:
            continue
        oid, count = Counter(owners.tolist()).most_common(1)[0]
        if oid not in rm or count < max(
            p["min_parent_points"],
            len(ix) * p["parent_share"],
            len(owners) * p["parent_door_share"],
        ):
            continue
        original = ix[seen[ix] & (native["instance_id"][ix] == oid)]
        all_ix = np.flatnonzero(current & (current_inst == output_id))
        to_check.setdefault(oid, {})[int(output_id)] = (original, all_ix)
    pairs = [(k, g) for k, g in to_check.items() if len(g) > 1]
    changes = np.zeros(m, "i4")
    audit = []
    sensor = None
    try:
        for oid, group in pairs:
            obs = select_crops(rm[oid], nc["door"])
            if (
                obs is None
                or obs[0] < p["min_positive_frames"]
                or obs[1] < p["min_positive_share"]
            ):
                continue
            if sensor is None:
                traj = (
                    trajectory
                    if isinstance(trajectory, dict)
                    else json.loads(Path(trajectory).read_bytes())
                )
                if (
                    traj.get("gt_at_inference")
                    or traj["matrix_convention"] != "T_world_camera_m"
                ):
                    raise ValueError("An estimated native RGB-D trajectory is required")
                poses = {
                    int(e["frame_id"]): np.array(e["T_world_camera_m"]).reshape(4, 4)
                    for e in traj["poses"]
                    if e["valid"]
                }
                if not poses:
                    break
                up = np.median([-t[:3, 1] for t in poses.values()], axis=0)
                norm = np.linalg.norm(up)
                if not np.isfinite(norm) or norm < 1e-6:
                    break
                up /= norm
                sensor = Sensor(sensor_path)
            # The complete refined ID must fit the common surface, including inherited completion points.
            surfaces = {
                k: sample(coordinates(tight[v[1]]), 4096) for k, v in group.items()
            }
            observed = {k: coordinates(tight[v[0]]) for k, v in group.items()}
            connected = set()
            for a, b in combinations(sorted(group), 2):
                geom, stats = joint_geometry(surfaces[a], surfaces[b], up, p)
                common, fr, masks = (
                    covisible(observed[a], observed[b], obs[2], poses, sensor, p)
                    if geom
                    else (False, [], [])
                )
                audit.append(
                    dict(
                        native_id=int(oid),
                        pair=[a, b],
                        geometry=geom,
                        frames=fr,
                        detections=masks,
                        source_owner_points=[len(group[k][0]) for k in (a, b)],
                        current_points=[len(group[k][1]) for k in (a, b)],
                        baseline_door_points=[old_count[k] for k in (a, b)],
                        native_positive_frames=obs[0],
                        native_positive_share=obs[1],
                        approved=common,
                        **stats,
                    )
                )
                if common:
                    connected.add((a, b))
            order = sorted(
                group,
                key=lambda k: (
                    -int(old_count[k] > 0),
                    -old_count[k],
                    -len(group[k][1]),
                    k,
                ),
            )
            remaining = list(order)
            while remaining:
                canonical = remaining.pop(0)
                clique = [canonical]
                for piece in remaining[:]:
                    if all(tuple(sorted((piece, k))) in connected for k in clique):
                        clique.append(piece)
                        remaining.remove(piece)
                        assigned = group[piece][1]
                        changes[assigned] = canonical
                        audit.append(
                            {
                                "native_id": int(oid),
                                "source": piece,
                                "target": canonical,
                                "changed_points": len(assigned),
                            }
                        )
    finally:
        if sensor is not None:
            sensor.close()
    idx = np.flatnonzero(changes).astype("i4")
    assert np.all(current[idx]) and np.all(changes[idx] > 0)
    return idx, changes[idx], audit
