"""Support an RGB-D revisit with the independently aligned objects around it."""

import cv2
import numpy as np

from observation_identity import measured_points
from observation_places import feature_pair, measured_features


def _projections(regions, destination, transform):
    """Return projected mask support for every region pair under one measured camera pose."""
    masks = np.stack([region["mask"] for region in destination])
    target = destination[0]["frame"]
    height, width = target["depth"].shape
    intrinsic = target["intrinsics"]
    result = np.zeros((len(regions), len(destination)), dtype=np.float32)
    for i, region in enumerate(regions):
        mask = cv2.erode(region["mask"], np.ones((3, 3), np.uint8))
        y, x = np.nonzero(mask)
        if len(x) < 24:
            continue
        step = max(1, len(x) // 480)
        cloud, ok = measured_points(
            region["frame"], np.column_stack((x[::step], y[::step])) * 4.0
        )
        if ok.sum() < max(24, len(ok) * 0.55):
            continue
        xyz = cloud[ok] @ transform[:3, :3].T + transform[:3, 3]
        front = xyz[:, 2] > 0.2
        xyz = xyz[front]
        xy = np.rint(
            (xyz[:, :2] / xyz[:, 2, None] * intrinsic.diagonal()[:2] + intrinsic[:2, 2])
            / 4
        ).astype(int)
        inside = ((xy >= 0) & (xy < [width, height])).all(axis=1)
        if inside.sum() < max(24, ok.sum() * 0.40):
            continue
        u, v = xy[inside].T
        z = xyz[inside, 2]
        observed = target["depth"][v, u] * 0.001
        tolerance = 0.045 + 0.02 * z
        visible = (observed > 0.2) & (observed >= z - tolerance)
        if visible.sum() < max(24, len(z) * 0.60):
            continue
        consistent = visible & (np.abs(observed - z) <= tolerance)
        result[i] = masks[:, v[consistent], u[consistent]].sum(axis=1) / visible.sum()
    return result


def _distinct(regions, first, second):
    a, b = regions[first], regions[second]
    overlap = np.count_nonzero(a["mask"] & b["mask"])
    smaller = min(np.count_nonzero(a["mask"]), np.count_nonzero(b["mask"]))
    center_a = (a["box"][:2] + a["box"][2:]) / 2
    center_b = (b["box"][:2] + b["box"][2:]) / 2
    spacing = np.linalg.norm(center_a - center_b)
    return overlap <= 0.10 * smaller and spacing >= 28


def supported_pairs(past, current, transform, inliers, pairs):
    """Require reciprocal depth support and two other disjoint reciprocal region matches."""
    if min(len(past["regions"]), len(current["regions"])) < 1 or inliers < 20:
        return []
    old_ids, old = zip(*past["regions"].items())
    new_ids, new = zip(*current["regions"].items())
    forward = _projections(old, new, transform)
    reverse = _projections(new, old, np.linalg.inv(transform)).T
    appearance = np.linalg.norm(
        np.stack([e["foreground"][1] for e in old])[:, None]
        - np.stack([e["foreground"][1] for e in new]),
        axis=2,
    )
    scores = np.sqrt(forward * reverse)
    valid = (np.minimum(forward, reverse) >= 0.65) & (
        np.maximum(forward, reverse) >= 0.82
    )
    valid &= appearance < 82
    features = measured_features(past, current, pairs, transform)
    candidates = []
    for i, j in zip(*np.nonzero(valid)):
        score = scores[i, j]
        row_next = np.max(np.delete(scores[i], j), initial=0.0)
        col_next = np.max(np.delete(scores[:, j], i), initial=0.0)
        if score - max(row_next, col_next) >= 0.12:
            candidates.append((int(i), int(j), float(score)))
    candidates.sort(key=lambda x: (-x[2], x[0], x[1]))
    out = []
    for i, j, score in candidates:
        if old_ids[i] == new_ids[j]:
            continue
        supporters = []
        for a, b, support in candidates:
            if a == i or b == j or support < 0.81:
                continue
            if all(
                _distinct(old, a, x) and _distinct(new, b, y)
                for x, y in [(i, j)] + supporters
            ):
                supporters.append((a, b))
            if len(supporters) == 2:
                break
        if len(supporters) < 2:
            feature = feature_pair(old[i], new[j], features) if score >= 0.80 else None
            if feature is not None:
                out.append(
                    (
                        old_ids[i],
                        new_ids[j],
                        dict(
                            method="registered_surface_features",
                            earlier_frame=past["id"],
                            later_frame=current["id"],
                            pose_inliers=int(inliers),
                            forward=round(float(forward[i, j]), 3),
                            reverse=round(float(reverse[i, j]), 3),
                            **feature,
                        ),
                    )
                )
            continue
        out.append(
            (
                old_ids[i],
                new_ids[j],
                dict(
                    method="registered_neighborhood",
                    earlier_frame=past["id"],
                    later_frame=current["id"],
                    pose_inliers=int(inliers),
                    forward=round(float(forward[i, j]), 3),
                    reverse=round(float(reverse[i, j]), 3),
                    neighbors=[
                        dict(
                            earlier_track=old_ids[a],
                            later_track=new_ids[b],
                            forward=round(float(forward[a, b]), 3),
                            reverse=round(float(reverse[a, b]), 3),
                        )
                        for a, b in supporters
                    ],
                ),
            )
        )
    return out
