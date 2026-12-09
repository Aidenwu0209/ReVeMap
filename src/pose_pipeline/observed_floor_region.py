"""Expose an observed floor as a queryable surface without assigning it a physical instance."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .scene_graph import _basis


def observed_floor(graph, xyz, owners, is_floor, views):
    """Return measured floor rows, reported area and independent cameras, or None.

    A view is (frame_id, camera center, visible floor points). The caller supplies only
    floor-labelled points whose camera depth and appearance match the mapped surface.
    """
    if graph.get("world_up") is None:
        return None
    floor = np.flatnonzero((owners == 0) & is_floor)
    if len(floor) < 100:
        return None
    basis = _basis(graph["world_up"])
    observations = []
    for frame, pos, points in views:
        if len(points):
            observations.append(
                (int(frame), np.asarray(pos), np.asarray(points) @ basis)
            )
    if len(observations) < 2:
        return None
    coords = np.concatenate([p for _, _, p in observations])
    if len(coords) < 60:
        return None
    occupied = np.unique(np.floor(coords / [0.16, 0.16, 0.09]).astype(np.int64), axis=0)
    levels, counts = np.unique(occupied[:, 2], return_counts=True)
    height = (levels[counts.argmax()] + 0.5) * 0.09
    ballots = defaultdict(list)
    for frame, pos, points in observations:
        near = points[np.abs(points[:, 2] - height) <= 0.09]
        for xy in np.unique(np.floor(near[:, :2] / 0.24).astype(np.int64), axis=0):
            ballots[tuple(xy)].append((frame, pos))
    confirmed = {}
    for xy, seen in ballots.items():
        if len(seen) >= 2:
            first = seen[0]
            other = max(seen[1:], key=lambda item: np.linalg.norm(item[1] - first[1]))
            if np.linalg.norm(first[1] - other[1]) >= 0.12:
                confirmed[xy] = (first[0], other[0])
    if len(confirmed) < 12:
        return None
    tiles = np.stack(list(confirmed))
    adjacent = cKDTree(tiles).query_pairs(2.01, output_type="ndarray")
    co = coo_matrix(
        (np.ones(len(adjacent)), adjacent.T), shape=(len(tiles), len(tiles))
    )
    _, groups = connected_components(co, directed=False)
    good = np.flatnonzero(groups == np.bincount(groups).argmax())
    core = tiles[good]
    if len(core) < 12 or min(np.ptp(core, axis=0)) < 3:
        return None
    local = xyz[floor] @ basis
    close = np.flatnonzero(np.abs(local[:, 2] - height) <= 0.095)
    planar = (core + 0.5) * 0.24
    edge = cKDTree(planar).query(local[close, :2], distance_upper_bound=0.48)[0]
    selected = floor[close[np.isfinite(edge)]]
    if len(selected) < 100:
        return None
    frames = sorted({frame for xy in core for frame in confirmed[tuple(xy)]})
    return selected, frames, len(core)


def add_floor_edges(graph, node, floor_xyz, xyz, ids):
    """Infer an above/support edge only where the floor has actual nearby samples."""
    basis = _basis(graph["world_up"])
    floor = floor_xyz @ basis
    _, ix = np.unique(
        np.floor(floor[:, :2] / 0.075).astype(np.int64), axis=0, return_index=True
    )
    floor = floor[ix]
    tree = cKDTree(floor[:, :2])
    ordered = np.argsort(ids, kind="stable")
    keys, starts, lengths = np.unique(
        ids[ordered], return_index=True, return_counts=True
    )
    existing = {n["instance_id"] for n in graph["nodes"]}
    new = []
    for i, start, size in zip(keys, starts, lengths):
        if i not in existing or i == node["instance_id"] or size < 12:
            continue
        p = xyz[ordered[start : start + size]] @ basis
        _, vox = np.unique(
            np.floor(p / 0.05).astype(np.int64), axis=0, return_index=True
        )
        p = p[vox]
        if len(p) < 8 or np.quantile(p[:, 2], 0.65) < np.median(floor[:, 2]) + 0.08:
            continue
        foot = p[p[:, 2] <= np.quantile(p[:, 2], 0.2) + 0.04]
        d, closest = tree.query(foot[:, :2])
        near = d < 0.20
        if near.sum() < 4 or near.mean() < 0.45 or len(np.unique(closest[near])) < 3:
            continue
        gaps = foot[near, 2] - floor[closest[near], 2]
        if (gaps >= -0.045).mean() < 0.85:
            continue
        base = {
            "source": int(i),
            "target": node["instance_id"],
            "symmetric": False,
            "basis": "independently_observed_floor_footprint",
            "measured_foot_cells": int(near.sum()),
        }
        new.append(dict(base, relation="above"))
        contact = (gaps >= -0.035) & (gaps <= 0.08)
        if (
            contact.mean() >= 0.65
            and contact.sum() >= 4
            and len(np.unique(closest[near][contact])) >= 3
        ):
            new.append(dict(base, relation="supported_by"))
    return new


def add_observed_floor(graph, xyz, owners, floor_mask, views):
    """Return an augmented graph and rows belonging to the graph-only floor region."""
    import copy

    from .scene_graph import _validate_graph

    result = copy.deepcopy(graph)
    selection = observed_floor(graph, xyz, owners, floor_mask, views)
    if selection is None:
        return result, np.empty(0, dtype=np.int64), None
    rows, frames, tiles = selection
    endpoint = max((n["instance_id"] for n in graph["nodes"]), default=0) + 1
    region = max((n.get("region_id", 0) for n in graph["nodes"]), default=0) + 1
    floor = xyz[rows]
    node = {
        "instance_id": endpoint,
        "endpoint_id": endpoint,
        "endpoint_kind": "observation_region",
        "region_id": region,
        "map_instance_id": None,
        "label": "floor",
        "name": None,
        "point_count": len(floor),
        "centroid_m": floor.mean(axis=0).tolist(),
        "aabb_min_m": floor.min(axis=0).tolist(),
        "aabb_max_m": floor.max(axis=0).tolist(),
        "evidence_frames": frames,
        "independent_floor_tiles": tiles,
    }
    edges = add_floor_edges(result, node, floor, xyz, owners)
    result["nodes"].append(node)
    result["edges"].extend(edges)
    result["graph_region_points"] = int(graph.get("graph_region_points", 0)) + len(rows)
    _validate_graph(result)
    return result, rows, endpoint
