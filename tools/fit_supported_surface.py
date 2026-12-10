"""Fit an anchor-connected textured part on a mildly tilted, repeatedly observed support."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from fit_registered_surface import gather_depth, read_packet, view_votes
from scipy.spatial import cKDTree


def dominant_plane(points):
    rng = np.random.default_rng(721)
    sample = points[rng.choice(len(points), min(4000, len(points)), replace=False)]
    best = 0
    selected = None
    for _ in range(1200):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        count = (np.abs((sample - a) @ normal) < 0.010).sum()
        if count > best:
            best = count
            selected = (a, normal)
    if selected is None:
        raise ValueError("Support observations are collinear")
    a, normal = selected
    subset = points[np.abs((points - a) @ normal) < 0.012]
    center = np.median(subset, axis=0)
    _, singular, vectors = np.linalg.svd(subset - center, full_matrices=False)
    if singular[1] < 1e-8:
        raise ValueError("Support observations are collinear")
    return center, vectors[-1]


def repeated_support(views, origin, part, labels):
    observed, groups = gather_depth(views, origin, "support", 0.50)
    estimates = []
    for group in np.unique(groups):
        points = observed[groups == group]
        if len(points) > 25:
            center, normal = dominant_plane(points)
            estimates.append((group, center, normal))
    if len(estimates) < 3:
        raise ValueError("Fewer than three measured support planes")
    normals = np.stack([row[2] for row in estimates])
    agreement = np.abs(normals @ normals.T) > np.cos(np.radians(11))
    winner = np.argmax(agreement.sum(axis=1))
    supporting = np.flatnonzero(agreement[winner])
    if len(supporting) < 3:
        raise ValueError("Fewer than three independently agreeing support normals")
    aligned = (
        normals[supporting] * np.sign(normals[supporting] @ normals[winner])[:, None]
    )
    normal = np.median(aligned, axis=0)
    normal /= np.linalg.norm(normal)
    if (views[0]["pose"][:3, 3] - origin) @ normal < 0:
        normal = -normal
    heights = []
    for idx in supporting:
        group, center, _ = estimates[idx]
        height = (part[labels == group] - center) @ normal
        positive = height[(height >= 0.002) & (height < 0.045)]
        if len(positive) >= 10:
            heights.append(float(center @ normal + np.median(positive)))
    if not heights:
        raise ValueError(
            "No part-depth observations immediately above the measured support"
        )
    return normal, np.median(heights), [int(estimates[j][0]) for j in supporting]


def tangent(normal):
    axis = np.eye(3)[np.argmin(abs(normal))]
    axis = axis - (axis @ normal) * normal
    return axis / np.linalg.norm(axis)


def constrained_plane(views, anchors, support_normal, support_height):
    origin = anchors.mean(axis=0)
    point = origin + (support_height - origin @ support_normal) * support_normal
    axis = tangent(support_normal)
    axis2 = np.cross(support_normal, axis)
    depths, sources = gather_depth(views, origin, "direct", 0.27)
    sets = []
    for index in np.unique(sources):
        points = depths[sources == index]
        points = points[np.abs((points - point) @ support_normal) < 0.055]
        if len(points) >= 20:
            sets.append(points)
    if len(sets) < 3:
        raise ValueError("Fewer than three cameras have direct part-depth samples")
    best = -1.0
    result = None
    for su in np.arange(-0.15, 0.151, 0.025):
        for sv in np.arange(-0.15, 0.151, 0.025):
            if np.hypot(su, sv) > 0.16:
                continue
            normal = support_normal + su * axis + sv * axis2
            normal /= np.linalg.norm(normal)
            for offset in np.arange(-0.010, 0.0101, 0.002):
                a = point + offset * support_normal
                scores = [
                    np.mean(
                        np.maximum(0.0, 1 - (np.abs((p - a) @ normal) / 0.022) ** 2)
                    )
                    for p in sets
                ]
                score = np.mean(scores)
                if score > best:
                    best, result = score, (normal, float(a @ normal))
    return result


def texture_mask(view):
    gray = cv2.cvtColor(view["rgb"], cv2.COLOR_RGB2GRAY).astype("f4")
    strength = cv2.blur(abs(gray - cv2.GaussianBlur(gray, (5, 5), 0)), (5, 5))
    region = view["region"]
    threshold = (
        max(1.0, float(np.quantile(strength[region], 0.28))) if region.any() else 2.0
    )
    return region & (strength >= threshold)


def fit(anchors, views):
    center = np.median(anchors, axis=0)
    depth, labels = gather_depth(views, center, "region", 0.36)
    support_normal, support_height, groups = repeated_support(
        views, center, depth, labels
    )
    normal, height = constrained_plane(views, anchors, support_normal, support_height)
    point = center + (height - center @ normal) * normal
    axis = tangent(normal)
    axis2 = np.cross(axis, normal)
    y, x = np.mgrid[-0.34:0.341:0.0025, -0.34:0.341:0.0025]
    surface = point + x.ravel()[:, None] * axis + y.ravel()[:, None] * axis2
    near_anchor = cKDTree(anchors).query(surface)[0]
    near_depth = cKDTree(depth[np.abs(depth @ normal - height) < 0.025]).query(surface)[
        0
    ]
    votes = []
    for view in views:
        result = view_votes(surface, view)
        result["texture"] = view_votes(surface, {**view, "region": texture_mask(view)})[
            "region"
        ]
        votes.append(result)
    group = np.array([v["anchor_group"] for v in views])

    def count(field, subset):
        return np.sum([r[field] for r, keep in zip(votes, subset) if keep], axis=0)

    all_views = np.ones(len(views), bool)
    counts = count("region", all_views)
    eligible = (
        (count("body", group) >= 1)
        & (count("body", ~group) >= 2)
        & (count("support", all_views) <= 1)
        & (near_anchor < 0.25)
        & (count("region", group) >= 1)
        & (count("region", ~group) >= 1)
        & (count("direct", all_views) >= 2)
        & (count("texture", all_views) >= 2)
        & (near_depth < 0.075)
    )
    grid = eligible.reshape(x.shape).astype(np.uint8)
    _, components, _, _ = cv2.connectedComponentsWithStats(grid)
    touching = np.unique(
        components[(grid > 0) & (near_anchor.reshape(x.shape) < 0.028)]
    )
    eligible &= np.isin(components.ravel(), touching[touching > 0])
    color = np.sum([r["rgb"] * r["region"][:, None] for r in votes], axis=0)
    rgb = np.rint(color / np.maximum(1, counts[:, None])).astype(np.uint8)
    return {
        "xyz": surface[eligible].astype("f4"),
        "rgb": rgb[eligible],
        "support": counts[eligible].astype("u2"),
        "measured": count("measured", all_views)[eligible].astype("u2"),
        "distance": near_depth[eligible].astype("f4"),
        "texture_views": count("texture", all_views)[eligible].astype("u2"),
        "normal": normal,
        "support_normal": support_normal,
        "plane_origin": point,
        "support_camera_indices": np.asarray(groups, dtype="i4"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = fit(*read_packet(args.source_directory))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez_compressed(out, **result)
    print(f"Fitted {len(result['xyz'])} textured part vertices")


if __name__ == "__main__":
    main()
