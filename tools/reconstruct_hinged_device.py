"""Reconstruct a hinged display and its input surface from RGB-D evidence.

The caller supplies the existing device's ID and the open labels of both parts.
The fitted support and screen are local to an already registered device submap.
"""

import cv2
import numpy as np
from fit_registered_surface import gather_depth
from fit_supported_surface import dominant_plane, repeated_support
from scipy.spatial import cKDTree


def unit(x):
    return x / np.linalg.norm(x)


def rays(uv, view):
    q = np.column_stack((uv, np.ones(len(uv))))
    return q @ np.linalg.inv(view["K"][:3, :3]).T @ view["pose"][:3, :3].T


def project(points, view):
    pose = view["pose"]
    c = (points - pose[:3, 3]) @ pose[:3, :3]
    proj = c @ view["K"][:3, :3].T
    return proj[:, :2] / np.maximum(c[:, 2:], 0.01), c[:, 2]


def screen_candidate(view):
    gray = cv2.cvtColor(view["rgb"], cv2.COLOR_RGB2GRAY)
    bright = (view["body"] & (gray > 175)).astype("u1")
    contours = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    c = cv2.convexHull(max(contours, key=cv2.contourArea))
    if cv2.contourArea(c) < max(150, view["body"].sum() * 0.17):
        return None
    mask = cv2.fillConvexPoly(np.zeros_like(bright), c, 1).astype(bool)
    for ratio in (0.035, 0.045, 0.055):
        uv = cv2.approxPolyDP(c, cv2.arcLength(c, True) * ratio, True).reshape(-1, 2)
        if len(uv) == 4:
            uv = uv[uv[:, 1].argsort()]
            uv = np.vstack([uv[:2][uv[:2, 0].argsort()], uv[2:][uv[2:, 0].argsort()]])
            return uv, mask


def estimate_screen(view, candidate, center, up, level):
    uv, mask = candidate
    d = view["depth_m"]
    y, x = np.where(mask & (d > 0.22) & (d < 5.5))
    eye = view["pose"][:3, 3]
    measured = eye + rays(np.c_[x, y], view) * d[y, x, None]
    measured = measured[np.linalg.norm(measured - center, axis=1) < 0.55]
    if len(measured) < 120:
        return None
    pt, n = dominant_plane(measured)
    if n @ (eye - pt) < 0:
        n = -n
    if not -0.05 < n @ up < 0.70:
        return None
    r = rays(uv, view)
    if np.min(abs(r @ n)) < 0.1:
        return None
    z = ((pt - eye) @ n) / (r @ n)
    if np.min(z) < 0.2:
        return None
    corners = eye + r * z[:, None]
    widths = np.linalg.norm(corners[::2] - corners[1::2], axis=1)
    heights = np.linalg.norm(corners[:2] - corners[2:], axis=1)
    width, height = widths.mean(), heights.mean()
    hinge = corners[2:].mean(axis=0)
    if not (
        0.16 < width < 0.55
        and 1.05 < width / height < 2.4
        and -0.02 < hinge @ up - level < 0.09
    ):
        return None
    if np.ptp(widths) > 0.15 * width or np.ptp(heights) > 0.15 * height:
        return None
    inliers = abs((measured - pt) @ n) < 0.015
    if inliers.mean() < 0.65:
        return None
    return {
        "hinge": hinge,
        "normal": n,
        "width": width,
        "height": height,
        "count": inliers.sum(),
        "measured": measured[inliers],
    }


def axes(model):
    across = unit(np.cross(model["up"], model["normal"]))
    rise = np.cross(model["normal"], across)
    forward = np.cross(across, model["up"])
    return across, rise, forward


def rectangle(model, across, along):
    return (
        model["hinge"]
        + np.array([-0.5, 0.5, -0.5, 0.5])[:, None] * model["width"] * across
        + np.array([1, 1, 0, 0])[:, None] * model["height"] * along
    )


def registration(views, candidates, model):
    across, rise, _ = axes(model)
    panel = rectangle(model, across, rise)
    accepted = []
    for j, (view, candidate) in enumerate(zip(views, candidates)):
        if candidate is None:
            continue
        uv, z = project(panel, view)
        delta = candidate[0] - uv
        offset = np.median(delta, axis=0)
        if np.max(np.linalg.norm(delta - offset, axis=1)) > max(
            5, np.ptp(uv[:, 0]) * 0.12
        ):
            continue
        translation = (
            np.r_[offset, 0] @ np.linalg.inv(view["K"][:3, :3]).T
        ) * np.median(z)
        if np.linalg.norm(translation) > 0.10:
            continue
        accepted.append((j, translation @ view["pose"][:3, :3].T))
    if len(accepted) < 3 or len({views[j]["anchor_group"] for j, _ in accepted}) < 2:
        raise ValueError("The panel must be supported by three views across two groups")
    return accepted


def shift(eye, centers, translations):
    """Blend only close, agreeing registration witnesses."""
    d = np.linalg.norm(centers - eye, axis=1)
    ix = d.argsort()[:2]
    if len(ix) < 2 or d[ix[0]] > 1.2 or d[ix[1]] > 1.65:
        return np.zeros(3)
    if np.linalg.norm(translations[ix[0]] - translations[ix[1]]) > 0.055:
        return np.zeros(3)
    return np.average(translations[ix], axis=0, weights=1 / (0.05 + d[ix]))


def votes(xyz, views, candidates):
    evidence = []
    colors = []
    for v, candidate in zip(views, candidates):
        uv, z = project(xyz, v)
        x, y = np.rint(uv).astype(int).T
        h, w = v["body"].shape
        inside = (z > 0.22) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        body = v["body"][y, x] & inside
        panel = (
            (candidate[1][y, x] & inside)
            if candidate is not None
            else np.zeros_like(body)
        )
        depth = v["depth_m"][y, x]
        measured = body & (depth > 0.22) & (abs(z - depth) < 0.025)
        region = body & v["region"][y, x] & ~panel
        direct = region & v["direct"][y, x]
        colors.append(v["rgb"][y, x])
        evidence.append(np.stack([body, panel, region, direct, measured]))
    return np.array(evidence), np.array(colors)


def fit(anchors, views, pitch=0.0025):
    center = np.median(anchors, axis=0)
    dep, group = gather_depth(views, center, "region", 0.36)
    up, level, _ = repeated_support(views, center, dep, group)
    candidates = [screen_candidate(v) for v in views]
    fits = [
        estimate_screen(v, c, center, up, level)
        for v, c in zip(views, candidates)
        if c is not None
    ]
    valid = [x for x in fits if x is not None]
    if not valid:
        raise ValueError("No depth-backed panel")
    model = max(valid, key=lambda x: x["count"])
    model.update(up=up, level=level)
    corrections = registration(views, candidates, model)
    centers = np.array([views[j]["pose"][:3, 3] for j, _ in corrections])
    translations = np.stack([t for _, t in corrections])
    aligned = []
    for v in views:
        pose = v["pose"].copy()
        pose[:3, 3] -= shift(pose[:3, 3], centers, translations)
        aligned.append(dict(v, pose=pose))
    across, rise, forward = axes(model)
    hinge = model["hinge"]
    base = hinge + (level - hinge @ up) * up
    width = model["width"]
    if (
        abs((center - base) @ across) > width * 0.65
        or not -0.04 < (center - base) @ forward < width
    ):
        raise ValueError("Anchors disagree with panel location")
    data = {
        "centers": centers,
        "translations": translations,
        "hinge": hinge,
        "base": base,
        "up": up,
        "normal": model["normal"],
        "width": width,
        "height": model["height"],
        "inliers": model["count"],
    }
    groups = np.array([v["anchor_group"] for v in aligned])
    for part, origin, axis, length, bit, measures in [
        ("panel", hinge, rise, model["height"], 1, model["measured"]),
        ("input", base, forward, width * 0.72, 2, dep),
    ]:
        y, x = np.mgrid[0:length:pitch, -width / 2 : width / 2 : pitch]
        xyz = origin + x.reshape(-1, 1) * across + y.reshape(-1, 1) * axis
        evidence, colors = votes(xyz, aligned, candidates)
        counts = evidence.sum(0)
        bits = evidence[:, bit, :]
        mask = (
            (bits[groups].sum(0) > 0) & (bits[~groups].sum(0) > 0) & (counts[bit] >= 3)
        )
        if part == "input":
            mask &= counts[3] >= 2
        if mask.sum() < 100:
            raise ValueError("Insufficient part evidence")
        rgb = np.zeros((mask.sum(), 3), float)
        for j, k in enumerate(np.flatnonzero(mask)):
            rgb[j] = np.median(colors[bits[:, k], k], axis=0)
        data.update(
            {
                part + "_xyz": xyz[mask],
                part + "_rgb": np.rint(rgb).astype("u1"),
                part + "_votes": counts[:, mask].T.astype("u2"),
                part + "_nearest": cKDTree(measures).query(xyz[mask])[0],
            }
        )
    return data


def extend_footprint(model, views, previous):
    """Keep the measured parent slope and append nonoverlapping source-supported cells."""
    if (
        previous.ndim != 2
        or previous.shape[1] != 3
        or len(previous) < 50
        or not np.isfinite(previous).all()
    ):
        raise ValueError("Expected a finite fitted input plane")
    origin = previous.mean(axis=0)
    _, sigma, v = np.linalg.svd(previous - origin, full_matrices=False)
    tilt = v[-1]
    if sigma[1] < 0.05 or sigma[-1] > 0.06 * sigma[1] or abs(tilt @ model["up"]) < 0.95:
        raise ValueError("The old input surface is not a supported plane")
    if (
        abs((origin - model["base"]) @ tilt) > 0.035
        or np.linalg.norm(origin - model["base"]) > model["width"]
    ):
        raise ValueError("The old fit is too far from this device")
    xyz = model["input_xyz"]
    xyz = xyz - ((xyz - origin) @ tilt)[:, None] * tilt
    aligned = []
    for v in views:
        pose = v["pose"].copy()
        pose[:3, 3] -= shift(pose[:3, 3], model["centers"], model["translations"])
        aligned.append(dict(v, pose=pose))
    evidence, colors = votes(xyz, aligned, [screen_candidate(v) for v in aligned])
    counts = evidence.sum(0)
    group = np.array([v["anchor_group"] for v in aligned])
    distance = cKDTree(previous).query(xyz)[0]
    mask = (distance > 0.0021) & (counts[2] >= 3) & (counts[3] >= 2)
    mask &= (evidence[group, 2, :].sum(0) > 0) & (evidence[~group, 2, :].sum(0) > 0)
    rgb = np.array(
        [np.median(colors[evidence[:, 2, j], j], axis=0) for j in np.flatnonzero(mask)]
    ).reshape(-1, 3)
    measured, _ = gather_depth(views, origin, "region", 0.45)
    return {
        **model,
        "input_xyz": xyz[mask],
        "input_rgb": np.rint(rgb).astype("u1"),
        "input_votes": counts[:, mask].T.astype("u2"),
        "input_nearest": cKDTree(measured).query(xyz[mask])[0],
    }


def append_vertices(model, template, owner, screen_id, key_id):
    """Transfer existing names and ID only. The fitted samples are not detections."""
    if owner <= 0 or screen_id <= 0 or key_id <= 0 or screen_id == key_id:
        raise ValueError("Supply an existing device and two distinct open parts")
    if not np.any(
        (template["instance_id"] == owner) & (template["semantic_id"] == key_id)
    ):
        raise ValueError("No input part belongs to this owner")
    parts = []
    for part, term, bit in [("panel", screen_id, 1), ("input", key_id, 2)]:
        xyz = model[part + "_xyz"]
        rgb = model[part + "_rgb"]
        if (
            xyz.shape != (len(xyz), 3)
            or not np.isfinite(xyz).all()
            or rgb.shape != xyz.shape
        ):
            raise ValueError("Invalid fitted samples")
        out = np.zeros(len(xyz), dtype=template.dtype)
        for j, c in enumerate("xyz"):
            out[c] = xyz[:, j]
        for j, c in enumerate(("red", "green", "blue")):
            out[c] = rgb[:, j]
        out["semantic_id"] = out["display_semantic_id"] = term
        out["instance_id"] = owner
        out["naming_support"] = model[part + "_votes"][:, bit]
        for c in (
            "benchmark_semantic_id",
            "benchmark_instance_id",
            "native_object_id",
            "native_source_instance_id",
            "native_source_semantic_id",
        ):
            if c in out.dtype.names:
                out[c] = -1
        parts.append(out)
    return np.concatenate(parts)
