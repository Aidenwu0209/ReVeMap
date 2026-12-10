"""Anchor a graph of construction cameras using matched RGB-D features."""

from heapq import heappop, heappush

import cv2
import numpy as np


def features(rgb, depth, k, orb):
    keys, descriptors = orb.detectAndCompute(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None
    )
    if not keys:
        return None
    pixels = np.array([key.pt for key in keys])
    u, v = np.rint(pixels).astype(int).T
    z = depth[v, u]
    xyz = np.column_stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z))
    valid = (z > 0.26) & (z < 5.5)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        adjacent = depth[
            np.clip(v + dy, 0, depth.shape[0] - 1),
            np.clip(u + dx, 0, depth.shape[1] - 1),
        ]
        valid &= np.abs(adjacent - z) < 0.095
    return pixels[valid].astype("f4"), xyz[valid].astype("f4"), descriptors[valid]


def rigid_fit(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = b - rotation @ a
    return result


def matched_pose(source, target, k, shape):
    if source is None or target is None or min(len(source[0]), len(target[0])) < 18:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(source[2], target[2], k=2)
    good = [
        first
        for first, second in matches
        if first.distance < 0.77 * second.distance and first.distance < 66
    ]
    pairs = []
    taken = set()
    for match in sorted(good, key=lambda m: m.distance):
        if match.trainIdx not in taken:
            pairs.append(match)
            taken.add(match.trainIdx)
    if len(pairs) < 16:
        return None
    src = np.array([m.queryIdx for m in pairs])
    dst = np.array([m.trainIdx for m in pairs])
    a, b = source[1][src], target[1][dst]
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        a,
        target[0][dst],
        k,
        None,
        iterationsCount=70,
        reprojectionError=2.5,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 14:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    estimate = a @ rotation.T + tvec.ravel()
    difference = np.linalg.norm(estimate - b, axis=1)
    ray_error = np.linalg.norm(
        estimate[:, :2] / estimate[:, 2, None] - b[:, :2] / b[:, 2, None], axis=1
    )
    keep = (difference < 0.055) & (ray_error < 0.008)
    if keep.sum() < 13:
        return None
    transform = rigid_fit(a[keep].astype("f8"), b[keep].astype("f8"))
    residual = np.linalg.norm(a @ transform[:3, :3].T + transform[:3, 3] - b, axis=1)
    keep = residual < 0.038
    if keep.sum() < max(13, 0.35 * len(pairs)):
        return None
    pixels = source[0][src[keep]]
    bins = np.floor(pixels / (np.array(shape[::-1]) / 5))
    if (
        np.ptp(pixels[:, 0]) < 0.24 * shape[1]
        or np.ptp(pixels[:, 1]) < 0.16 * shape[0]
        or len(np.unique(bins, axis=0)) < 4
    ):
        return None
    transform = rigid_fit(a[keep].astype("f8"), b[keep].astype("f8"))
    count = int(keep.sum())
    cost = 0.012 + float(np.median(residual[keep])) + 1 / count
    return transform, cost, count


def anchored_poses(sensor, frames, primary):
    if not frames:
        return {}, {}, {"sampled": 0, "edges": 0, "connected": 0}
    cv2.setRNGSeed(78)
    orb = cv2.ORB_create(nfeatures=900, fastThreshold=10)
    observations = {}
    for frame in frames:
        depth = sensor.depth(frame).astype("f4") * 0.001
        observations[frame] = features(sensor.color(frame), depth, sensor.k, orb)
    centers = np.array([primary[f][:3, 3] for f in frames])
    edges = {f: [] for f in frames}
    inlier_counts = []
    for j, frame in enumerate(frames):
        candidates = {j - delta for delta in (1, 2, 4, 7) if j >= delta}
        if j > 12:
            distances = np.linalg.norm(centers[: j - 9] - centers[j], axis=1)
            if distances.min() < 1.7:
                candidates.add(int(distances.argmin()))
        for i in sorted(candidates):
            previous = frames[i]
            match = matched_pose(
                observations[previous],
                observations[frame],
                sensor.k[:3, :3].astype("f8"),
                sensor.shape,
            )
            if match is None:
                continue
            transform, cost, count = match
            inlier_counts.append(count)
            edges[previous].append((frame, cost, np.linalg.inv(transform)))
            edges[frame].append((previous, cost, transform))
    root = frames[0]
    costs = {root: 0.0}
    poses = {root: primary[root]}
    hops = {root: 0}
    queue = [(0.0, root)]
    while queue:
        cost, frame = heappop(queue)
        if cost != costs[frame]:
            continue
        for nxt, edge_cost, relative in edges[frame]:
            total = cost + edge_cost
            if total < costs.get(nxt, np.inf):
                costs[nxt] = total
                poses[nxt] = poses[frame] @ relative
                hops[nxt] = hops[frame] + 1
                heappush(queue, (total, nxt))
    return (
        poses,
        hops,
        {
            "sampled": len(frames),
            "edges": len(inlier_counts),
            "connected": len(poses),
            "anchor": root,
            "median_inliers": float(np.median(inlier_counts)) if inlier_counts else 0.0,
        },
    )
