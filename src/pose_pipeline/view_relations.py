"""Fuse frame-indexed, depth-verified surface observations into a completed object graph."""

from collections import defaultdict
import copy

import numpy as np
from scipy.spatial import cKDTree

from .scene_graph import _basis, _label, _validate_graph


def _bearing(upper, lower):
    """Require a distributed, approximately horizontal surface under the object's observed base."""
    if len(upper) < 7 or len(lower) < 12:
        return 0
    hi, lo = np.quantile(upper[:, 2], [0.80, 0.15])
    if hi - lo < 0.065 or np.median(upper[:, 2]) < np.median(lower[:, 2]) + 0.035:
        return 0
    foot = upper[upper[:, 2] <= lo + 0.055]
    surface = lower[(lower[:, 2] >= lo - 0.105) & (lower[:, 2] <= lo + 0.045)]
    if len(surface) < 6 or len(foot) < 3:
        return 0
    tree = cKDTree(surface[:, :2])
    dist, idx = tree.query(foot[:, :2], k=3, distance_upper_bound=0.12)
    keep = np.isfinite(dist[:, -1])
    if np.count_nonzero(keep) < 3:
        return 0
    foot, idx = foot[keep], idx[keep]
    heights = surface[idx, 2]
    gap = foot[:, 2] - np.median(heights, axis=1)
    ok = (np.ptp(heights, axis=1) <= 0.036) & (gap >= -0.023) & (gap <= 0.085)
    if np.count_nonzero(ok) < 3:
        return 0
    patch = np.unique(idx[ok])
    plane = surface[patch]
    if len(plane) < 5 or np.ptp(plane[:, 2]) > 0.075:
        return 0
    # A vertical edge or a narrow line of points cannot supply an observed supporting patch.
    spread = np.linalg.svd(plane[:, :2] - plane[:, :2].mean(axis=0), compute_uv=False)
    if spread[1] / np.sqrt(len(plane)) < 0.023:
        return 0
    return int(np.count_nonzero(ok))


def surface_relations(graph, views):
    """Return a new graph. Each view is (frame, centre in metres, XYZ, physical/region IDs)."""
    nodes = _validate_graph(graph)
    result = copy.deepcopy(graph)
    basis = (
        _basis(graph["world_up"]) if graph.get("world_up") is not None else np.eye(3)
    )
    gravity = graph.get("world_up") is not None
    centers, votes = [], defaultdict(dict)
    extent = {
        i: float(np.asarray(n["centroid_m"]) @ basis[:, 2]) for i, n in nodes.items()
    }

    def observe(key, group, frame, n):
        previous = votes[key].get(group)
        if previous is None or previous[0] < n:
            votes[key][group] = (n, frame)

    seen_frames = set()
    frame_centers = {}
    for frame, camera, xyz, owners in views:
        if type(frame) is not int or frame < 0 or frame in seen_frames:
            raise ValueError(
                "Each frame must be supplied once with a nonnegative integer ID"
            )
        seen_frames.add(frame)
        camera, xyz, owners = np.asarray(camera), np.asarray(xyz), np.asarray(owners)
        if (
            camera.shape != (3,)
            or not np.isfinite(camera).all()
            or xyz.shape != (len(owners), 3)
            or owners.ndim != 1
            or owners.dtype.kind not in "iu"
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Invalid frame surface observations")
        frame_centers[frame] = camera.copy()
        distances = (
            np.linalg.norm(np.asarray(centers) - camera, axis=1) if centers else []
        )
        if len(distances) and min(distances) < 0.12:
            group = int(np.argmin(distances))
        else:
            group = len(centers)
            centers.append(camera.copy())
        valid = np.flatnonzero(owners > 0)
        order = valid[np.argsort(owners[valid], kind="stable")]
        ids, starts, counts = np.unique(
            owners[order], return_index=True, return_counts=True
        )
        surfaces = {}
        for oid, start, count in zip(ids, starts, counts):
            if int(oid) not in nodes or count < 3:
                continue
            pts = xyz[order[start : start + count]] @ basis
            surfaces[int(oid)] = (pts, pts.min(axis=0), pts.max(axis=0), cKDTree(pts))
        for i, (a, al, ah, _) in surfaces.items():
            for j, (b, bl, bh, tree) in surfaces.items():
                if j <= i:
                    continue
                gap = np.maximum(0, np.maximum(al - bh, bl - ah))
                if np.linalg.norm(gap) > 0.50:
                    continue
                dist, nn = tree.query(a, distance_upper_bound=0.50)
                near = np.isfinite(dist)
                count = min(int(near.sum()), len(np.unique(nn[near])))
                if count < 3:
                    continue
                observe((i, j, "near"), group, frame, count)
                if (
                    gravity
                    and np.linalg.norm(gap) <= 0.13
                    and abs(extent[i] - extent[j]) >= 0.03
                ):
                    upper, lower = (i, j) if extent[i] > extent[j] else (j, i)
                    bearing = _bearing(surfaces[upper][0], surfaces[lower][0])
                    if bearing:
                        observe((upper, lower, "supported_by"), group, frame, bearing)
    by_key = {(e["source"], e["target"], e["relation"]): e for e in result["edges"]}
    counts = defaultdict(int)
    support_proposals = []
    for key, evidence in sorted(votes.items()):
        used = []
        for n, frame in sorted(evidence.values(), key=lambda item: (-item[0], item[1])):
            if all(
                np.linalg.norm(frame_centers[frame] - frame_centers[other]) >= 0.12
                for _, other in used
            ):
                used.append((n, frame))
        if len(used) < 2:
            continue
        info = {
            "frames": sorted(frame for _, frame in used),
            "positions": len(used),
            "minimum_separation_m": 0.12,
            "surface_cells": sum(n for n, _ in used),
        }
        edge = by_key.get(key)
        if edge is None:
            if key[2] == "near":
                edge = by_key.get((key[1], key[0], key[2]))
            if edge is None:
                edge = {
                    "source": key[0],
                    "target": key[1],
                    "relation": key[2],
                    "symmetric": key[2] == "near",
                    "basis": "multiview_measured_surface",
                }
                if key[2] == "supported_by":
                    support_proposals.append(dict(edge, view_evidence=info))
                    continue
                result["edges"].append(edge)
                counts[key[2]] += 1
        edge["view_evidence"] = info
    result["view_support_candidates"] = support_proposals
    result["surface_relation_observations"] = {
        "frames": len(seen_frames),
        "positions": len(centers),
        "new_edges": dict(counts),
    }
    _validate_graph(result)
    return result


def add_measured_parts(graph, records):
    """Add graph-only endpoints from paired camera measurements with a physical owner."""
    nodes = _validate_graph(graph)
    result = copy.deepcopy(graph)
    by_object = defaultdict(list)
    # The caller supplies explicit, observed part words and independently witnessed geometry.
    # Pose positions from distinct reconstructed branches cannot witness one another.
    for record in records:
        parent = int(record["owner"])
        if (
            parent not in nodes
            or nodes[parent].get("endpoint_kind", "map_instance") != "map_instance"
        ):
            continue
        part, whole = (
            str(record["part"]).strip().casefold(),
            str(record["whole"]).strip().casefold(),
        )
        if (
            not part
            or not whole
            or part in {whole, "unknown", "unlabeled", "otherfurniture"}
        ):
            continue
        owner_terms = {nodes[parent]["label"], nodes[parent].get("name")}
        if _label(whole) not in {_label(term) for term in owner_terms if term}:
            continue
        first, second = int(record["source_frame"]), int(record["witness_frame"])
        cameras = np.asarray(
            [record["source_center"], record["witness_center"]], dtype=float
        )
        point = np.asarray(record["point"], dtype=float)
        if (
            cameras.shape != (2, 3)
            or not np.isfinite(cameras).all()
            or point.shape != (3,)
            or not np.isfinite(point).all()
            or min(first, second) < 0
        ):
            raise ValueError("Invalid measured part observation")
        if first == second or np.linalg.norm(cameras[0] - cameras[1]) < 0.12:
            continue
        by_object[parent, whole, part].append((point, first, second))
    endpoint = max(nodes, default=0)
    for (parent, whole, part), rows in sorted(by_object.items()):
        xyz = np.asarray([p for p, _, _ in rows])
        cells = np.unique(np.floor(xyz / 0.015).astype(np.int64), axis=0)
        if len(cells) < 6:
            continue
        frames = sorted({f for _, a, b in rows for f in (a, b)})
        endpoint += 1
        label = "screen" if whole == "laptop" and part == "monitor" else part
        result["nodes"].append(
            {
                "instance_id": endpoint,
                "endpoint_id": endpoint,
                "endpoint_kind": "observed_part",
                "map_instance_id": None,
                "parent_instance_id": parent,
                "parent_name": whole,
                "label": label,
                "measured_term": part,
                "name": None,
                "point_count": len(rows),
                "centroid_m": xyz.mean(axis=0).tolist(),
                "aabb_min_m": xyz.min(axis=0).tolist(),
                "aabb_max_m": xyz.max(axis=0).tolist(),
                "evidence_frames": frames,
            }
        )
        result["edges"].append(
            {
                "source": endpoint,
                "target": parent,
                "relation": "part_of",
                "symmetric": False,
                "basis": "paired_camera_surface_and_physical_owner",
                "view_evidence": {
                    "frames": frames,
                    "occupied_cells": len(cells),
                    "minimum_separation_m": 0.12,
                },
            }
        )
    _validate_graph(result)
    return result
