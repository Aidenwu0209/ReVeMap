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
        touches_edge=bool(
            x.min() == 0 or y.min() == 0
            or x.max() == small.shape[1] - 1 or y.max() == small.shape[0] - 1
        ),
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


def attach_metric_depth(frame, depth, intrinsic_matrix):
    h, w = frame["gray"].shape
    frame["depth"] = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    frame["intrinsics"] = np.asarray(intrinsic_matrix[:3, :3], np.float64)


def measured_points(frame, uv):
    xy = np.rint(uv / 4).astype(int)
    h, w = frame["depth"].shape
    xy = np.clip(xy, [0, 0], [w - 1, h - 1])
    z = frame["depth"][xy[:, 1], xy[:, 0]].astype(float) * 0.001
    k = frame["intrinsics"]
    points = np.column_stack(
        ((uv[:, 0] - k[0, 2]) * z / k[0, 0], (uv[:, 1] - k[1, 2]) * z / k[1, 1], z)
    )
    return points, (z > 0.2) & (z < 8)


def measured_motion(past, current, pair):
    if pair is None or len(pair[0]) < 14:
        return None
    u, v = pair
    first, ok1 = measured_points(past, u)
    second, ok2 = measured_points(current, v)
    keep = ok1 & ok2
    if keep.sum() < 14:
        return None
    first, second, v = first[keep], second[keep], v[keep]
    k = current["intrinsics"]
    good, rv, tv, matches = cv2.solvePnPRansac(
        first,
        v,
        k,
        None,
        iterationsCount=100,
        reprojectionError=3.5,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not good or matches is None or len(matches) < 12:
        return None
    rotation = cv2.Rodrigues(rv)[0]
    ix = matches.ravel()
    error = np.linalg.norm(first[ix] @ rotation.T + tv.ravel() - second[ix], axis=1)
    hits = ix[error < 0.04 + 0.02 * second[ix, 2]]
    # Require distributed scene support as well as measured depth in the new view.
    if len(hits) < max(12, len(ix) * 0.65) or np.any(
        np.ptp(v[hits], axis=0) < [75, 55]
    ):
        return None
    return rotation, tv.ravel(), len(hits)


def depth_overlap(source, target, rotation, translation):
    frame, other = source["frame"], target["frame"]
    inside = cv2.erode(source["mask"], np.ones((3, 3), np.uint8)) > 0
    y, x = np.nonzero(inside)
    if len(x) < 20:
        return 0.0
    step = max(1, len(x) // 600)
    cloud, valid = measured_points(frame, np.column_stack((x[::step], y[::step])) * 4.0)
    if valid.sum() < max(18, 0.45 * len(valid)):
        return 0.0
    cloud = cloud[valid] @ rotation.T + translation
    cloud = cloud[cloud[:, 2] > 0.2]
    if not len(cloud):
        return 0.0
    k = other["intrinsics"]
    xy = np.rint(
        (cloud[:, :2] / cloud[:, 2, None] * [k[0, 0], k[1, 1]] + k[:2, 2]) / 4
    ).astype(int)
    h, w = target["mask"].shape
    on_image = ((xy >= 0) & (xy < [w, h])).all(axis=1)
    xy = xy[on_image]
    z = cloud[on_image, 2]
    observed = other["depth"][xy[:, 1], xy[:, 0]] * 0.001
    consistent = (abs(z - observed) < 0.045 + 0.02 * z) & (
        target["mask"][xy[:, 1], xy[:, 0]] > 0
    )
    return float(consistent.sum() / valid.sum())


def match_measured_regions(old, current, cache):
    if (
        not old
        or not current
        or "depth" not in old["frame"]
        or "depth" not in current["frame"]
    ):
        return None
    a, b = old["frame"], current["frame"]
    frame = a["id"]
    if frame not in cache:
        cache[frame] = correspondence(a, b)
    key = ("motion", frame)
    if key not in cache:
        cache[key] = measured_motion(a, b, cache[frame])
    motion = cache[key]
    if motion is None:
        return None
    rot, trans, inliers = motion
    forward = depth_overlap(old, current, rot, trans)
    if forward < 0.52:
        return None
    reverse = depth_overlap(current, old, rot.T, -trans @ rot)
    # Clipping can explain a change in visible area. A small one-sided overlap
    # can also join a multipart detection to just one of its parts.
    if (
        min(forward, reverse) < 0.52
        or max(forward, reverse) < 0.72
        or abs(forward - reverse) > 0.28
    ):
        return None
    return 0.15 + 0.5 * (1 - min(forward, reverse)), dict(
        method="registered_rgbd_masks",
        source_frame=frame,
        pose_depth_inliers=inliers,
        forward_overlap=round(forward, 3),
        reverse_overlap=round(reverse, 3),
    )


def visible_depth_agreement(source, target, transform):
    """Fraction of the earlier surface inside the camera and supported there."""
    frame = source["frame"]
    other = target["frame"]
    interior = cv2.erode(source["mask"], np.ones((3, 3), np.uint8))
    y, x = np.nonzero(interior)
    if len(x) < 48:
        return None
    step = max(1, len(x) // 700)
    cloud, valid = measured_points(frame, np.column_stack((x[::step], y[::step])) * 4.0)
    if valid.sum() < max(40, len(valid) * 0.65):
        return None
    cloud = cloud[valid] @ transform[:3, :3].T + transform[:3, 3]
    cloud = cloud[cloud[:, 2] > 0.2]
    if len(cloud) == 0:
        return None
    k = other["intrinsics"]
    pixels = cloud[:, :2] / cloud[:, 2, None] * k.diagonal()[:2] + k[:2, 2]
    uv = np.rint(pixels / 4).astype(int)
    h, w = other["depth"].shape
    inside = ((uv >= 0) & (uv < [w, h])).all(axis=1)
    if inside.sum() < max(36, 0.12 * valid.sum()):
        return None
    u, v = uv[inside].T
    if min(np.ptp(u), np.ptp(v)) < 4:
        return None
    z = cloud[inside, 2]
    observed = other["depth"][v, u] * 0.001
    support = (target["mask"][v, u] > 0) & (abs(observed - z) < 0.045 + 0.02 * z)
    return float(inside.sum() / valid.sum()), float(support.mean()), int(inside.sum())


def match_clipped_regions(source, target):
    """Recover a recent clipped sighting in one continuous RGB-D odometry segment."""
    if not source or not target:
        return None
    past, now = source["frame"], target["frame"]
    if "pose" not in past or "pose" not in now or past["epoch"] != now["epoch"]:
        return None
    if not 0 < now["id"] - past["id"] <= 10:
        return None
    if not (source["touches_edge"] or target["touches_edge"]):
        return None
    transform = np.linalg.solve(now["pose"], past["pose"])
    forward = visible_depth_agreement(source, target, transform)
    if forward is None or forward[1] < 0.90:
        return None
    reverse = visible_depth_agreement(target, source, np.linalg.inv(transform))
    if reverse is None or reverse[1] < 0.90:
        return None
    # A truncated observation must lose surface outside the image. A partially
    # matching object in the middle of the image is ambiguous.
    clipped_now = forward[0] <= 0.75 and reverse[0] >= 0.90 and target["touches_edge"]
    clipped_before = reverse[0] <= 0.75 and forward[0] >= 0.90 and source["touches_edge"]
    if not (clipped_now or clipped_before):
        return None
    return dict(
        method="clipped_rgbd_masks", source_frame=past["id"],
        forward_visible=round(forward[0], 3), reverse_visible=round(reverse[0], 3),
        forward_agreement=round(forward[1], 3), reverse_agreement=round(reverse[1], 3),
        forward_samples=forward[2], reverse_samples=reverse[2],
    )
