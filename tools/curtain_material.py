"""Confirm proposed curtain surfaces using independent RGB-D observations of cloth folds."""

from contextlib import closing

import cv2
import numpy as np
from curtain_observations import representatives
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from view_consensus import visible


def anchor_support(points, colors, anchors, anchor_colors):
    if not len(anchors):
        return np.zeros(len(points), bool)
    distances, indices = cKDTree(anchors).query(
        points, k=np.arange(1, min(100, len(anchors)) + 1), distance_upper_bound=0.32
    )
    valid = indices < len(anchors)
    safe = np.minimum(indices, len(anchors) - 1)
    difference = np.linalg.norm(
        anchor_colors[safe].astype("f4") - colors[:, None], axis=2
    )
    compatible = valid & (difference < 62)
    return (
        (compatible.sum(axis=1) >= 12)
        & ((compatible & (distances <= 0.16)).sum(axis=1) >= 3)
        & np.any(compatible & (distances <= 0.10), axis=1)
    )


def axis_bow(depth, radius, axis):
    # A plane projects to an affine inverse-depth function under perspective.
    # The midpoint deviation below measures bending in metres, even on oblique planes.
    left = np.roll(depth, radius, axis=axis)
    right = np.roll(depth, -radius, axis=axis)
    inner_left = np.roll(depth, radius // 2, axis=axis)
    inner_right = np.roll(depth, -(radius // 2), axis=axis)
    valid = (
        (left > 0.22)
        & (right > 0.22)
        & (depth > 0.22)
        & (inner_left > 0.22)
        & (inner_right > 0.22)
    )
    for a, b in (
        (left, inner_left),
        (inner_left, depth),
        (depth, inner_right),
        (inner_right, right),
    ):
        valid &= np.abs(a - b) < (0.075 + 0.012 * depth)
    valid[:radius, :] = False
    valid[-radius:, :] = False
    valid[:, :radius] = False
    valid[:, -radius:] = False
    harmonic = 2 * left * right / np.maximum(0.01, left + right)
    return depth - harmonic, valid


def fold_observations(rgb, raw_depth):
    depth = cv2.medianBlur(raw_depth, 5).astype("f4") * 0.001
    gray = cv2.GaussianBlur(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4"), (0, 0), 2.25
    )
    dx = cv2.Sobel(gray, -1, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(gray, -1, 0, 1, ksize=3, scale=0.125)
    # Requiring both signs removes simple monotonic shading and a single straight edge.
    plus = cv2.blur(np.maximum(dx, 0), (37, 19))
    minus = cv2.blur(np.maximum(-dx, 0), (37, 19))
    horizontal = plus + minus
    vertical = cv2.blur(np.abs(dy), (37, 19))
    soft = (np.minimum(plus, minus) >= 0.16) & (horizontal >= 0.74)
    soft &= (horizontal >= 1.18 * vertical) & (horizontal <= 12.0)
    surface = np.zeros(depth.shape, bool)
    for radius in (8, 16, 24):
        horiz, okh = axis_bow(depth, radius, 1)
        vert, okv = axis_bow(depth, max(4, radius // 2), 0)
        smoothed = cv2.blur(np.where(okh, horiz, 0.0), (3, 7))
        valid_fraction = cv2.blur(okh.astype("f4"), (3, 7))
        strength = np.abs(smoothed) / np.maximum(valid_fraction, 0.01)
        # Suppress horizontal boundaries such as slats and skirting.
        # Keep geometry from a smaller radius when a larger radius crosses an occlusion.
        rejected = okh & okv & (strength < 1.45 * np.abs(vert) + 0.002)
        same_radius = (
            okh & okv & (valid_fraction > 0.84) & (strength >= 0.008) & ~rejected
        )
        surface |= same_radius
    measured = surface & soft
    vicinity = cv2.blur(measured.astype("f4"), (41, 31)) >= 0.075
    return surface.ravel(), soft.ravel(), measured.ravel(), vicinity.ravel()


def select_material(points, colors, anchors, anchor_colors, poses, cam, frames):
    candidate_first, candidate_inverse = representatives(points, 0.032)
    anchor_first, _ = (
        representatives(anchors, 0.035)
        if len(anchors)
        else (np.empty(0, dtype=int), np.empty(0, dtype=int))
    )
    centers, rgb = points[candidate_first], colors[candidate_first]
    support = anchor_support(
        centers, rgb, anchors[anchor_first], anchor_colors[anchor_first]
    )
    n = len(centers)
    witnessed = np.zeros((5, n), dtype=np.uint16)
    for f in frames:
        if f not in poses:
            continue
        dep = cam.depth(f)
        photo = cam.color(f)
        ids, pixels = visible(centers, poses[f], cam, dep, photo.reshape(-1, 3), rgb, 0)
        if not len(ids):
            continue
        geo, soft, full, nearby = fold_observations(photo, dep)
        for counter, value in zip(
            witnessed,
            [
                np.ones(len(ids), bool),
                geo[pixels],
                soft[pixels],
                full[pixels],
                nearby[pixels],
            ],
        ):
            counter[ids] += value
    seen, curved, soft, joint, nearby = witnessed
    # The shape and the material should recur when the camera moves.
    seed = support & ((joint >= 2) | ((curved >= 3) & (soft >= 2) & (nearby >= 2)))
    accept = seed.copy()
    if seed.any():
        d, j = cKDTree(centers[seed]).query(centers, k=1)
        rgb_delta = np.linalg.norm(rgb - rgb[seed][j], axis=1)
        accept |= (
            (d <= 0.12) & (rgb_delta < 39) & (seen >= 2) & (nearby >= 2) & (soft >= 1)
        )
    return accept[candidate_inverse], {
        "representative": candidate_first,
        "inverse": candidate_inverse,
        "witnessed": witnessed,
        "anchored": support,
        "seed": seed,
        "accepted": accept,
    }


def review(
    registered, colors, branches, sensor, semantic, proposed, curtain_id, frames
):
    accepted = []
    diagnostics = []
    with closing(AlignedSensor(sensor)) as cam:
        for lo, hi, poses in branches:
            scoped = proposed[(proposed >= lo) & (proposed < hi)]
            if not len(scoped):
                continue
            anchor = np.flatnonzero(semantic[lo:hi] == curtain_id) + lo
            passed, feature = select_material(
                registered[scoped],
                colors[scoped].astype("f4"),
                registered[anchor],
                colors[anchor],
                poses,
                cam,
                frames,
            )
            accepted.append(scoped[passed])
            diagnostics.append((scoped, feature))
    out = (
        np.sort(np.concatenate(accepted)).astype("i4")
        if accepted
        else np.empty(0, "i4")
    )
    return out, diagnostics
