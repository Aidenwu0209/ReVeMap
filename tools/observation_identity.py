"""Compare original masked observations under a locally supported image transform."""

import cv2
import numpy as np


def describe_frame(gray, rgb, sift, frame):
    points, descriptors = sift.detectAndCompute(gray, None)
    return dict(
        id=frame,
        pixels=np.asarray([p.pt for p in points], np.float32).reshape(-1, 2),
        descriptors=descriptors,
        rgb=cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
        gray=cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
    )


def describe_region(mask, frame):
    small = cv2.resize(
        mask,
        (frame["gray"].shape[1], frame["gray"].shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    y, x = np.nonzero(small)
    if not len(x):
        return None
    box = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], float) * 4
    color = frame["rgb"]
    inside = small.astype(bool)
    width = max(3, min(19, int(np.sqrt(inside.sum()) / 4)))
    outer = (
        cv2.dilate(small, np.ones((width * 2 + 1, width * 2 + 1), np.uint8)).astype(
            bool
        )
        & ~inside
    )
    if not outer.any():
        return None
    crop = small[y.min() : y.max() + 1, x.min() : x.max() + 1]
    silhouette = (
        cv2.resize(crop.astype(np.float32), (32, 24), interpolation=cv2.INTER_AREA)
        > 0.5
    )

    def colors(region):
        return np.percentile(color[region], [20, 50, 80], axis=0)

    return dict(
        frame=frame,
        mask=small.astype(np.uint8),
        box=box,
        shape=silhouette,
        foreground=colors(inside),
        surround=colors(outer),
    )


def inside(points, box):
    return ((points >= box[:2]) & (points < box[2:])).all(axis=1)


def correspondence(a, b):
    da, db = a["descriptors"], b["descriptors"]
    if da is None or db is None or min(len(da), len(db)) < 8:
        return None
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.74 * n.distance]
    if len(good) < 6:
        return None
    good.sort(key=lambda m: m.distance)
    used = set()
    pairs = []
    for match in good:
        if match.trainIdx not in used:
            pairs.append(match)
            used.add(match.trainIdx)
    return a["pixels"][[m.queryIdx for m in pairs]], b["pixels"][
        [m.trainIdx for m in pairs]
    ]


def match_regions(old, current, cache):
    if not old or not current:
        return None
    frame = old["frame"]["id"]
    if frame not in cache:
        cache[frame] = correspondence(old["frame"], current["frame"])
    pair = cache[frame]
    if pair is None:
        return None
    a, b = old["box"], current["box"]

    def expanded(x):
        pad = np.clip((x[2:] - x[:2]) * 0.65, 32, 105)
        return x + np.r_[-pad, pad]

    u, v = pair
    local = inside(u, expanded(a)) & inside(v, expanded(b))
    if local.sum() < 6:
        return None
    u, v = u[local], v[local]
    warp, ok = cv2.estimateAffinePartial2D(
        u, v, method=cv2.RANSAC, ransacReprojThreshold=4, maxIters=300, confidence=0.995
    )
    if warp is None or ok.sum() < 6:
        return None
    sel = ok.ravel().astype(bool)
    u, v = u[sel], v[sel]
    if min(np.ptp(v, axis=0)) < 10:
        return None
    scale = np.linalg.norm(warp[:, 0])
    if not 0.30 <= scale <= 3.2:
        return None
    # Require local image structure and compare the actual shapes in a common grid.
    affine = warp.copy()
    affine[:, 2] /= 4
    mask = current["mask"].astype(bool)
    size = (mask.shape[1], mask.shape[0])
    warped = cv2.warpAffine(old["mask"], affine, size, flags=cv2.INTER_NEAREST).astype(
        bool
    )
    both = mask & warped
    if both.sum() < 15:
        return None
    covered = both.sum() / max(1, mask.sum())
    retained = both.sum() / max(1, warped.sum())
    if min(covered, retained) < 0.52 or max(covered, retained) < 0.70:
        return None
    source = cv2.warpAffine(old["frame"]["gray"], affine, size)
    delta = np.abs(source[both].astype(float) - current["frame"]["gray"][both])
    if np.median(delta) > 26 or np.percentile(delta, 80) > 55:
        return None
    w, h = size
    p = np.clip(np.rint(v / 4).astype(int), 0, [w - 1, h - 1])
    near = cv2.dilate(current["mask"], np.ones((5, 5), np.uint8))
    support = int(near[p[:, 1], p[:, 0]].sum())
    if support < 3:
        # Featureless foregrounds still require a surrounding, two-axis textured support.
        center = (b[:2] + b[2:]) / 2
        if (
            len(v) < 12
            or not ((v.min(0) < center) & (v.max(0) > center)).all()
            or min(covered, retained) < 0.68
        ):
            return None
    score = (
        0.08
        + 0.33 * (1 - min(covered, retained))
        + 0.12 * np.median(delta) / 26
        + 0.06 * min(1, 6 / len(v))
    )
    return float(score), dict(
        method="registered_rgb_masks",
        source_frame=frame,
        inlier_matches=len(v),
        foreground_or_boundary_matches=support,
        current_overlap=round(float(covered), 3),
        past_overlap=round(float(retained), 3),
        median_gray_error=round(float(np.median(delta)), 1),
    )


def projected_depth_uncertainty(pts, center, rotation):
    # Includes variation of visible surface samples and a quantization/calibration floor.
    lo, hi = np.percentile(pts, [15, 85], axis=0)
    trimmed = pts[((pts >= lo) & (pts <= hi)).all(axis=1)]
    cloud = np.cov(trimmed.T) if len(trimmed) >= 4 else np.diag(((hi - lo) / 2) ** 2)
    floor = (0.025 + 0.015 * center[2]) ** 2
    return rotation @ (cloud + np.eye(3) * floor) @ rotation.T


def compare_appearance(past, current):
    """A short-term appearance hypothesis requires both object and surrounding contrast."""
    if not past or not current:
        return None
    a, b = past["box"], current["box"]
    w, h = a[2:] - a[:2]
    ww, hh = b[2:] - b[:2]
    if min(w, h, ww, hh) < 15 or min(w * h, ww * hh) < 850:
        return None
    aspect_error = abs(np.log(w / h / (ww / hh)))
    scale_error = abs(np.log(w * h / (ww * hh)))
    if aspect_error > 0.70 or scale_error > 1.9:
        return None
    S, T = past["shape"], current["shape"]
    silhouette = max(
        np.logical_and(z, T).sum() / max(1, np.logical_or(z, T).sum())
        for z in [S, np.fliplr(S)]
    )
    if silhouette < 0.72 or max(S.mean(), T.mean()) > 0.92:
        return None
    fg = np.mean(abs(past["foreground"] - current["foreground"]))
    context = np.mean(abs(past["surround"] - current["surround"]))
    a = past["foreground"][1] - past["surround"][1]
    b = current["foreground"][1] - current["surround"][1]
    magnitude = min(np.linalg.norm(a), np.linalg.norm(b))
    alignment = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
    if fg > 27 or context > 44 or magnitude < 24 or alignment < 0.75:
        return None
    error = (
        0.32
        + 0.27 * (1 - silhouette)
        + 0.10 * fg / 27
        + 0.09 * context / 44
        + 0.06 * aspect_error / 0.7
    )
    return float(error), dict(
        method="short_term_appearance_hypothesis",
        source_frame=past["frame"]["id"],
        silhouette_iou=round(float(silhouette), 3),
        foreground_color_mae=round(float(fg), 2),
        surround_color_mae=round(float(context), 2),
        contrast_alignment=round(alignment, 3),
    )
