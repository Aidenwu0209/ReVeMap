"""Fit an anchor-connected planar part from segmented, registered RGB-D source cameras."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def packet_path(directory, filename, expected_hash):
    path = directory / filename
    if expected_hash is not None:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_hash:
            raise ValueError(f"Source checksum mismatch for {filename}")
    return path


def read_packet(directory):
    spec = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    anchor_path = packet_path(directory, spec["anchors"], spec.get("anchors_sha"))
    anchors = np.load(anchor_path, allow_pickle=False)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 3
        or not len(anchors)
        or not np.isfinite(anchors).all()
    ):
        raise ValueError("Expected finite 3D anchor vertices")
    views = []
    seen_files = set()
    source_frames = set()
    for entry in spec["views"]:
        path = packet_path(directory, entry["file"], entry.get("sha256"))
        filename = path.resolve()
        identity = (entry["segment"], entry.get("source_frame", filename))
        if filename in seen_files or identity in source_frames:
            raise ValueError("A source frame can only contribute one view")
        seen_files.add(filename)
        source_frames.add(identity)
        with np.load(path, allow_pickle=False) as packet:
            view = {
                k: packet[k]
                for k in (
                    "K",
                    "pose",
                    "depth_m",
                    "rgb",
                    "body",
                    "direct",
                    "region",
                    "support",
                )
            }
        shape = view["depth_m"].shape
        if len(shape) != 2 or min(shape) < 1 or view["rgb"].shape != (*shape, 3):
            raise ValueError("Depth and RGB dimensions differ")
        if view["rgb"].dtype != np.uint8:
            raise ValueError("Expected uint8 RGB")
        for key in ("body", "direct", "region", "support"):
            if view[key].shape != shape:
                raise ValueError(f"Mask {key} differs from depth dimensions")
            view[key] = view[key].astype(bool)
        k = view["K"]
        pose = view["pose"]
        if (
            k.shape not in ((3, 3), (4, 4))
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
        ):
            raise ValueError("Expected finite pinhole camera intrinsics")
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.001)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=0.001)
        ):
            raise ValueError("Expected a rigid camera-to-world pose")
        view["anchor_group"] = entry["segment"] == spec["anchor_segment"]
        views.append(view)
    if (
        sum(v["anchor_group"] for v in views) < 1
        or sum(not v["anchor_group"] for v in views) < 2
    ):
        raise ValueError(
            "At least one anchor-segment and two other-segment views are needed"
        )
    return anchors, views


def gather_depth(views, center, mask_name, radius):
    clouds = []
    sources = []
    for index, view in enumerate(views):
        depth = view["depth_m"]
        y, x = np.where(view[mask_name] & (depth > 0.22) & (depth < 5.5))
        z = depth[y, x]
        k = view["K"]
        camera = np.column_stack(
            ((x - k[0, 2]) / k[0, 0] * z, (y - k[1, 2]) / k[1, 1] * z, z)
        )
        pose = view["pose"]
        world = camera @ pose[:3, :3].T + pose[:3, 3]
        points = world[np.linalg.norm(world - center, axis=1) < radius]
        clouds.append(points)
        sources.extend([index] * len(points))
    return np.concatenate(clouds), np.asarray(sources)


def fit_plane(points, sources, anchors, preferred=None):
    if len(points) < 3:
        raise ValueError("Insufficient local depth samples for a plane")
    rng = np.random.default_rng(614)
    frames = np.unique(sources)
    masks = [sources == f for f in frames]
    best = -np.inf
    selected = None
    for _ in range(1600):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length <= 1e-12:
            continue
        normal /= length
        if preferred is not None and abs(normal @ preferred) < 0.92:
            continue
        distance = np.abs((points - a) @ normal)
        weight = np.maximum(0, 1 - (distance / 0.012) ** 2)
        score = sum(min(65, weight[mask].sum()) for mask in masks)
        if preferred is not None:
            residual = np.abs((anchors - a) @ normal)
            score += 0.7 * np.maximum(0, 1 - (residual / 0.028) ** 2).sum()
        if score > best:
            best = score
            selected = distance < 0.012
    if selected is None or selected.sum() < 3:
        raise ValueError("No non-degenerate local plane")
    weights = np.zeros(len(points))
    for mask in masks:
        subset = mask & selected
        weights[subset] = 1 / max(65, subset.sum())
    center = np.average(points, axis=0, weights=weights)
    _, singular, vectors = np.linalg.svd(
        (points - center) * np.sqrt(weights[:, None]), full_matrices=False
    )
    if singular[1] < 1e-8:
        raise ValueError("Local depth samples lie on a line")
    return center, vectors[-1]


def view_votes(surface, view):
    pose, k = view["pose"], view["K"]
    camera = (surface - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    x = np.rint(camera[:, 0] / np.maximum(0.05, z) * k[0, 0] + k[0, 2]).astype(int)
    y = np.rint(camera[:, 1] / np.maximum(0.05, z) * k[1, 1] + k[1, 2]).astype(int)
    h, w = view["depth_m"].shape
    inside = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (z > 0.22)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    depth = view["depth_m"][y, x]
    visible = inside & ((depth < 0.18) | (z < depth + 0.08) | ~np.isfinite(depth))
    body = view["body"][y, x] & visible
    return {
        "body": body,
        "direct": view["direct"][y, x] & visible,
        "region": view["region"][y, x] & visible,
        "support": view["support"][y, x] & visible,
        "measured": body & (depth > 0.2) & (np.abs(z - depth) < 0.04),
        "rgb": view["rgb"][y, x],
    }


def fit(anchors, views):
    origin = np.median(anchors, axis=0)
    depth, sources = gather_depth(views, origin, "region", 0.36)
    table, table_sources = gather_depth(views, origin, "support", 0.50)
    _, table_normal = fit_plane(table, table_sources, anchors)
    center, normal = fit_plane(depth, sources, anchors, table_normal)
    if (views[0]["pose"][:3, 3] - center) @ normal < 0:
        normal = -normal
    origin = origin - ((origin - center) @ normal) * normal
    axis = np.eye(3)[np.argmin(abs(normal))]
    axis = axis - (axis @ normal) * normal
    axis /= np.linalg.norm(axis)
    axis2 = np.cross(axis, normal)
    y, x = np.mgrid[-0.36:0.361:0.0025, -0.36:0.361:0.0025]
    surface = origin + x.ravel()[:, None] * axis + y.ravel()[:, None] * axis2
    near_anchor = cKDTree(anchors).query(surface)[0]
    near_depth = cKDTree(depth[np.abs((depth - center) @ normal) < 0.025]).query(
        surface
    )[0]
    votes = [view_votes(surface, v) for v in views]
    group = np.array([v["anchor_group"] for v in views])

    def count(field, subset):
        return np.sum([r[field] for r, keep in zip(votes, subset) if keep], axis=0)

    all_views = np.ones(len(views), bool)
    observed = count("region", all_views)
    measurement = count("measured", all_views)
    eligible = (
        (np.linalg.norm(surface - np.median(anchors, axis=0), axis=1) < 0.25)
        & (count("body", group) >= 1)
        & (count("body", ~group) >= 2)
        & (count("support", all_views) <= 1)
        & (count("direct", group) >= 1)
        & (count("region", ~group) >= 2)
        & (count("direct", all_views) >= 2)
        & (near_depth < 0.045)
        & (near_anchor < 0.19)
    )
    grid = eligible.reshape(x.shape).astype(np.uint8)
    _, components, _, _ = cv2.connectedComponentsWithStats(grid)
    touching = np.unique(
        components[(grid > 0) & (near_anchor.reshape(x.shape) < 0.025)]
    )
    eligible &= np.isin(components.ravel(), touching[touching > 0])
    weighted = np.sum([r["rgb"] * r["region"][:, None] for r in votes], axis=0)
    rgb = np.rint(weighted / np.maximum(1, observed[:, None])).astype(np.uint8)
    return {
        "xyz": surface[eligible].astype("f4"),
        "rgb": rgb[eligible],
        "support": observed[eligible].astype("u2"),
        "measured": measurement[eligible].astype("u2"),
        "distance": near_depth[eligible].astype("f4"),
        "normal": normal,
        "support_normal": table_normal,
        "plane_origin": center,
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
    print(f"Fitted {len(result['xyz'])} connected surface points")


if __name__ == "__main__":
    main()
