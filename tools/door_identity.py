"""Decide when a spatially supported patch warrants a new door instance."""

from contextlib import ExitStack

import numpy as np
from observed_color_guard import Sensor, coordinates
from retain_witnessed_doors import estimated_poses, measured_witness, select_crops
from scipy.ndimage import label
from scipy.spatial import cKDTree

POLICY = {
    "existing_min_points": 24,
    "existing_vote_share": 0.80,
    "existing_radius_m": 0.18,
    "panel_min_points": 120,
    "panel_min_retained_share": 0.15,
    "panel_min_frames": 6,
    "panel_min_positive_share": 0.78,
    "panel_min_direct_share": 0.35,
    "panel_min_height_m": 0.85,
    "panel_min_width_m": 0.32,
    "panel_min_axis_share": 0.45,
    "cell_m": 0.08,
    "panel_min_cells": 28,
    "panel_min_connected_share": 0.65,
}


def local_existing(target, old_xyz, old_ids, policy=POLICY):
    """Find a consistent, nearby surviving door of the same native instance."""
    keep = np.zeros(len(target), bool)
    if len(old_ids) < policy["existing_min_points"]:
        return 0, keep
    ids, counts = np.unique(old_ids, return_counts=True)
    pos = counts.argmax()
    if counts[pos] < max(
        policy["existing_min_points"], policy["existing_vote_share"] * len(old_ids)
    ):
        return 0, keep
    anchors = old_xyz[old_ids == ids[pos]]
    dist = cKDTree(anchors).query(target, k=3)[0][:, -1]
    keep = dist <= policy["existing_radius_m"]
    if keep.sum() < policy["existing_min_points"]:
        return 0, np.zeros_like(keep)
    return int(ids[pos]), keep


def new_panel(xyz, direct, object_points, up, observation, policy=POLICY):
    """Require an observed, coherent 2-D surface that spans a substantial part of its source door."""
    n = len(xyz)
    share = n / object_points
    stat = {
        "spatial_points": n,
        "native_points": object_points,
        "spatial_share": share,
        "direct_on_spatial": int(direct.sum()),
        "direct_share": float(direct.mean()) if n else 0.0,
        "height_m": 0.0,
        "width_m": 0.0,
        "occupied_cells": 0,
        "largest_connected_share": 0.0,
    }
    if n < policy["panel_min_points"] or share < policy["panel_min_retained_share"]:
        return False, "small_fragment", stat
    if (
        observation["frames"] < policy["panel_min_frames"]
        or observation["positive_share"] < policy["panel_min_positive_share"]
        or stat["direct_share"] < policy["panel_min_direct_share"]
    ):
        return False, "insufficient_direct_views", stat
    # Measure only points backed by actual crops and sensor depth in the refined map.
    pts = xyz[direct]
    xy = pts - np.median(pts, axis=0)
    vertical = xy @ up
    flat = xy - vertical[:, None] * up
    _, _, axes = np.linalg.svd(flat, full_matrices=False)
    panel = np.column_stack([vertical, flat @ axes[0]])
    lower, upper = np.quantile(panel, [0.02, 0.98], axis=0)
    extent = upper - lower
    stat.update(height_m=float(extent[0]), width_m=float(extent[1]))
    original = np.asarray(observation["height_width_m"])
    if (
        extent[0] < policy["panel_min_height_m"]
        or extent[1] < policy["panel_min_width_m"]
        or np.any(extent < policy["panel_min_axis_share"] * original)
    ):
        return False, "partial_extent", stat
    trimmed = panel[np.all((panel >= lower) & (panel <= upper), axis=1)]
    if len(trimmed) == 0:
        return False, "no_interior", stat
    ij = np.unique(np.floor((trimmed - lower) / policy["cell_m"]).astype(int), axis=0)
    # Sparse, disconnected islands cannot establish a separate door leaf.
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    components, _ = label(grid, np.ones((3, 3), int))
    largest = int(np.bincount(components[grid]).max())
    stat.update(occupied_cells=len(ij), largest_connected_share=largest / len(ij))
    if largest < policy["panel_min_cells"] or largest < policy[
        "panel_min_connected_share"
    ] * len(ij):
        return False, "disconnected_support", stat
    return True, "supported_new_panel", stat


def filter_identities(
    native,
    tight,
    native_door_code,
    door_code,
    base_sem,
    base_inst,
    indices,
    tags,
    objects,
    records,
    trajectory,
    sensor_path,
):
    """Assign surviving IDs locally. Create a new ID only for a directly observed door leaf."""
    if not objects:
        return indices, tags, []
    n = len(native)
    xyz = coordinates(tight)
    candidate = np.zeros(len(tight), dtype="i4")
    candidate[indices] = tags
    confirmed = np.zeros_like(candidate)
    existing_ids = set(np.unique(base_inst[(base_sem == door_code) & (base_inst > 0)]))
    native_doors = native["semantic_id"] == native_door_code
    owners = native["instance_id"]
    names = {rec["instance_id"]: rec for rec in records}
    audit = []
    sensor = None
    with ExitStack() as resources:
        for obj in objects:
            owner, tag = obj["native_id"], obj["output_id"]
            domain = native_doors & (owners == owner)
            points = np.flatnonzero(domain & (candidate[:n] == tag))
            anchors = np.flatnonzero(
                domain & (base_sem[:n] == door_code) & (base_inst[:n] > 0)
            )
            take = np.ones(len(points), bool)
            assigned = tag
            metrics = {}
            reason = "retained_existing_id"
            if tag not in existing_ids:
                nearby, close = local_existing(
                    xyz[points], xyz[anchors], base_inst[anchors]
                )
                if nearby:
                    reason, assigned, take = "near_surviving_id", nearby, close
                elif obj["mode"] == "lost_panel":
                    total = int(domain.sum())
                    direct = np.zeros(len(points), bool)
                    up = np.array([0.0, 0.0, 1.0])
                    if len(points) >= max(
                        POLICY["panel_min_points"],
                        total * POLICY["panel_min_retained_share"],
                    ):
                        if sensor is None:
                            poses, gravity = estimated_poses(trajectory)
                            sensor = Sensor(sensor_path)
                            resources.callback(sensor.close)
                        evidence = select_crops(names[owner], native_door_code)
                        if gravity is not None and evidence is not None:
                            up = gravity
                            direct = measured_witness(
                                xyz[points], evidence[2], poses, sensor
                            )
                    accept, reason, metrics = new_panel(
                        xyz[points], direct, total, up, obj
                    )
                    take[:] = accept
                else:
                    reason = "no_supported_existing_id"
                    take[:] = False
            confirmed[points[take]] = assigned
            audit.append(
                {
                    **obj,
                    **metrics,
                    "decision": reason,
                    "accepted_points": int(take.sum()),
                    "assigned_id": int(assigned) if take.any() else None,
                }
            )

    # A fringe point follows three close accepted samples of the same candidate and final ID.
    primary = np.flatnonzero(confirmed[:n])
    fringe = indices[(indices >= n) | (owners[np.minimum(indices, n - 1)] <= 0)]
    if len(fringe) and len(primary) >= 3:
        distance, nearest = cKDTree(xyz[primary]).query(xyz[fringe], k=3)
        neighbors = primary[nearest]
        agree = np.all(candidate[neighbors] == candidate[fringe, None], axis=1)
        agree &= np.all(
            confirmed[neighbors] == confirmed[neighbors[:, 0], None], axis=1
        )
        take = agree & (distance[:, -1] <= 0.065)
        confirmed[fringe[take]] = confirmed[neighbors[take, 0]]
    kept = np.flatnonzero(confirmed)
    return kept, confirmed[kept], audit
