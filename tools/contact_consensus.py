"""Conservative surface and support evidence for physical relation queries."""

from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree


def endpoint_halo(xyz, endpoints, limit=0.05):
    """Return sparse endpoint hints for relation lookup. Never edit an ID or name."""
    p = np.asarray(xyz)
    o = np.asarray(endpoints)
    if (
        p.shape != (len(o), 3)
        or o.ndim != 1
        or o.dtype.kind not in "iu"
        or np.any(o < 0)
        or not np.isfinite(p).all()
        or not 0 < limit <= 0.06
    ):
        raise ValueError(
            "Expected measured positions in metres and nonnegative endpoints"
        )
    assigned = np.flatnonzero(o > 0)
    empty = np.empty(0, "i4")
    if len(assigned) < 5:
        return empty, empty
    tree = cKDTree(p[assigned])
    out = []
    blank = np.flatnonzero(o == 0)
    for start in range(0, len(blank), 65536):
        j = blank[start : start + 65536]
        d, k = tree.query(p[j], k=5, distance_upper_bound=limit * 1.8)
        ok = (d[:, 0] < limit) & np.isfinite(d[:, -1])
        a = assigned[k[ok]]
        ids = o[a]
        # Reject ambiguous contacts and degenerate samples.
        keep = (ids == ids[:, 0, None]).all(axis=1) & (
            np.linalg.norm(np.ptp(p[a], axis=1), axis=1) > 0.014
        )
        out.append(np.column_stack((j[ok][keep], ids[keep, 0])))
    if not out:
        return empty, empty
    result = np.concatenate(out)
    return result[:, 0].astype(np.int64), result[:, 1].astype(o.dtype)


def refine_support(graph, xyz, endpoints):
    """Transfer a witnessed support to a second compatible part of a measured carrier."""
    from pose_pipeline.scene_graph import _validate_graph

    _validate_graph(graph)
    g = deepcopy(graph)
    if g["world_up"] is None:
        return g
    up = np.asarray(g["world_up"], float)
    up = up / np.linalg.norm(up)
    points = np.asarray(xyz)
    ids = np.asarray(endpoints)
    if points.shape != (len(ids), 3) or ids.ndim != 1 or not np.isfinite(points).all():
        raise ValueError("Invalid geometry")
    edges = {(e["source"], e["target"], e["relation"]) for e in g["edges"]}
    labels = {n["instance_id"]: n["label"].strip().casefold() for n in g["nodes"]}
    neighbors = defaultdict(set)
    vertical = defaultdict(set)
    for a, b, r in edges:
        if r == "near":
            neighbors[a].add(b)
            neighbors[b].add(a)
        if r in ("above", "supported_by"):
            vertical[a].add(b)
    order = np.argsort(ids)
    index, starts, counts = np.unique(ids[order], return_counts=True, return_index=True)
    lookup = {int(k): order[x : x + c] for k, x, c in zip(index, starts, counts)}
    local = {}

    def samples(k):
        if k not in local:
            p = points[lookup.get(k, [])]
            j = np.unique(np.floor(p / 0.018).astype("i4"), axis=0, return_index=True)[
                1
            ]
            p = p[j]
            local[k] = p, cKDTree(p), p @ up
        return local[k]

    for a, b, rel in sorted(edges):
        if rel != "supported_by" or labels[b] in (
            "",
            "unknown",
            "wall",
            "floor",
            "ceiling",
        ):
            continue
        for c in sorted(neighbors[b] & neighbors[a]):
            if labels[c] != labels[b] or (a, c, "supported_by") in edges:
                continue
            # A second path through an existing upper object would close a cycle.
            seen = {c}
            todo = [c]
            while todo:
                x = todo.pop()
                for y in vertical[x] - seen:
                    todo.append(y)
                    seen.add(y)
            if a in seen:
                continue
            p, _, h = samples(a)
            q, _, z = samples(b)
            t, tree, l = samples(c)
            if min(len(p), len(q), len(t)) < 15:
                continue
            # Carrier fragments have to share distributed geometry and top elevation.
            if abs(np.quantile(z, 0.94) - np.quantile(l, 0.94)) > 0.09:
                continue
            d, ix = tree.query(q)
            linked = d < 0.055
            if linked.mean() < 0.15 or len(np.unique(ix[linked])) < max(
                10, 0.10 * len(t)
            ):
                continue
            height = float(np.median(h) - np.median(l))
            if height < 0.08:
                continue
            d, ix = tree.query(p)
            delta = h - l[ix]
            touches = (
                (d < 0.085)
                & (delta >= -0.008)
                & (delta < 0.075)
                & (h < np.quantile(h, 0.22))
                & (l[ix] >= np.quantile(l, 0.68))
            )
            if touches.sum() < 4 or len(np.unique(ix[touches])) < 3:
                continue
            evidence = {
                "bearing_estimate": "shared_carrier_contact",
                "carrier_witness": int(b),
                "vertical_gap_m": float(np.median(delta[touches])),
                "contact_cells": int(touches.sum()),
            }
            for name in ("above", "supported_by"):
                if (a, c, name) not in edges:
                    g["edges"].append(
                        {
                            "source": a,
                            "target": c,
                            "relation": name,
                            "symmetric": False,
                            **evidence,
                        }
                    )
                    edges.add((a, c, name))
            vertical[a].add(c)
    _validate_graph(g)
    return g
