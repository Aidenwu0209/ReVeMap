"""Input-plane query for an active panel verified in a registered RGB-D view."""

import cv2
import numpy as np
from reconstruct_hinged_device import axes, project, rectangle


def panel_visible(pred, k, shape, model):
    """Projected screen must face this view and stay inside the recorded frame."""
    pose = np.asarray(pred)
    across, rise, _ = axes(model)
    panel = rectangle(model, across, rise)
    delta = pose[:3, 3] - model["hinge"]
    if model["normal"] @ delta <= 0.45 * np.linalg.norm(delta):
        return False
    uv, z = project(panel, {"pose": pose, "K": k})
    h, w = shape[:2]
    return bool(
        z.min() > 0.25
        and np.all(uv >= 1)
        and uv[:, 0].max() < w - 1
        and uv[:, 1].max() < h - 1
    )


def refine_pose(pred, k, rgb, model):
    pose = np.array(pred)
    across, rise, _ = axes(model)
    panel = rectangle(model, across, rise)
    delta = pose[:3, 3] - model["hinge"]
    facing = model["normal"] @ delta / np.linalg.norm(delta)
    if facing < 0.35:
        return None
    uv, z = project(panel, {"pose": pose, "K": k})
    if z.min() < 0.25:
        return None
    H, W = rgb.shape[:2]
    if np.any(uv < 1) or np.max(uv[:, 0]) >= W - 1 or np.max(uv[:, 1]) >= H - 1:
        return None
    shape = uv[[0, 1, 3, 2]]
    region = cv2.contourArea(shape.astype("f4"))
    if region < 100:
        return None
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contours = cv2.findContours(
        (g > 175).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    best = None
    for c in contours:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if not 0.65 * region < area < 1.42 * region:
            continue
        M = cv2.moments(hull)
        ctr = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        offset = ctr - uv.mean(axis=0)
        translation = np.r_[offset, 0] @ np.linalg.inv(k[:3, :3]).T * np.median(z)
        if np.linalg.norm(translation) > 0.10:
            continue
        inter = cv2.intersectConvexConvex(
            (shape + offset).astype("f4"), hull.astype("f4")
        )[0]
        iou = inter / (region + area - inter)
        if iou < 0.76:
            continue
        if best is None or best[0] < iou:
            best = (iou, translation)
    if best is None:
        return None
    pose[:3, 3] -= pose[:3, :3] @ best[1]
    return pose


def confirm_rays(
    grid,
    local,
    vertices,
    rgb,
    depth,
    registered,
    candidate_start,
    screen_id,
    input_id,
    device_id,
    background,
):
    """Recover only appearance-supported rays lacking a contradictory measured depth."""
    active = (local >= candidate_start) & (grid < candidate_start)
    y, x = np.where(active)
    target = local[y, x]
    old = grid[y, x]
    ref = vertices[target]
    old_word = vertices["semantic_id"][old]
    allow = (old < 0) | (
        (vertices["grounded_name_id"][old] == 0)
        & ((vertices["instance_id"][old] <= 0) | np.isin(old_word, list(background)))
    )
    allow &= ref["instance_id"] == device_id
    p = np.column_stack([ref[t] for t in "xyz"])
    z = (p - registered[:3, 3]) @ registered[:3, 2]
    d = depth[y, x]
    allow &= (d <= 0.18) | (d >= 10) | (abs(z - d) <= np.maximum(0.033, 0.01 * z))
    color = rgb[y, x].astype(float)
    mean = color.mean(axis=1)
    sat = np.ptp(color, axis=1)
    parent_rgb = np.column_stack(
        [vertices[c][old] for c in ("red", "green", "blue")]
    ).astype(float)
    old_error = np.linalg.norm(color - parent_rgb, axis=1)
    label = ref["semantic_id"]
    panel = (label == screen_id) & (mean > 171) & (sat < 90)
    key = (label == input_id) & (mean < 135) & (sat < 38)
    allow &= (panel | key) & ((old_error > 32) | (old < 0))
    out = grid.copy()
    out[y[allow], x[allow]] = target[allow]
    return out
