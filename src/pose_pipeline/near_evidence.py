"""Surface and independent-view evidence for selective near queries on pre-existing graph edges."""

import numpy as np
from scipy.spatial import cKDTree


def near_features(graph, xyz, owners):
    """Compute symmetric features from source measurements, without any reference labels."""
    surfaces = {}
    order = np.argsort(owners, kind="stable")
    ids, starts, counts = np.unique(
        owners[order], return_index=True, return_counts=True
    )
    for oid, start, size in zip(ids, starts, counts):
        if oid <= 0:
            continue
        points = xyz[order[start : start + size]]
        _, i = np.unique(
            np.floor(points / 0.04).astype(np.int64), axis=0, return_index=True
        )
        if len(i) > 8000:
            i = i[np.linspace(0, len(i) - 1, 8000, dtype=int)]
        points = points[i]
        surfaces[int(oid)] = (points, cKDTree(points))
    result = {}
    for edge in graph["edges"]:
        x, y = edge["source"], edge["target"]
        if edge["relation"] != "near" or x not in surfaces or y not in surfaces:
            continue
        p, first = surfaces[x]
        q, second = surfaces[y]
        d1 = second.query(p, distance_upper_bound=0.71)[0].clip(0, 0.71)
        d2 = first.query(q, distance_upper_bound=0.71)[0].clip(0, 0.71)
        witness = edge.get("view_evidence", {})
        values = [
            min(d1.min(), d2.min()),
            float(edge.get("aabb_gap_m", 0)),
            np.log1p(witness.get("positions", 0)),
            np.log1p(witness.get("surface_cells", 0)),
            np.log1p(min(len(p), len(q))),
            np.log1p(max(len(p), len(q))),
        ]
        for quantile in (0.02, 0.10, 0.30):
            distances = (np.quantile(d1, quantile), np.quantile(d2, quantile))
            values.extend(sorted(distances))
        for radius in (0.12, 0.28, 0.40, 0.50):
            nearby = (np.count_nonzero(d1 <= radius), np.count_nonzero(d2 <= radius))
            values.extend(np.log1p(sorted(nearby)))
        result[min(x, y), max(x, y)] = np.asarray(values, dtype=float)
    return result


def score_near(features, policy):
    mean, scale, coef = [
        np.asarray(policy[k], dtype=float) for k in ("mean", "scale", "coefficient")
    ]
    if any(
        a.shape != (20,) or not np.isfinite(a).all() for a in (mean, scale, coef)
    ) or np.any(scale <= 0):
        raise ValueError("Invalid near-edge evidence coefficients")
    return {
        key: float(
            1
            / (
                1
                + np.exp(
                    -np.clip((v - mean) @ (coef / scale) + policy["intercept"], -45, 45)
                )
            )
        )
        for key, v in features.items()
    }


def annotate_near(graph, xyz, owners):
    """Attach the development-calibrated alternative while preserving ordinary near edges."""
    import json
    from importlib.resources import files

    resource = files("revemap").joinpath("resources", "near_relation_model.json")
    policy = json.loads(resource.read_text(encoding="utf-8"))
    scores = score_near(near_features(graph, xyz, owners), policy)
    for edge in graph["edges"]:
        if edge["relation"] == "near":
            key = tuple(sorted((edge["source"], edge["target"])))
            if key in scores:
                edge["near_evidence_score"] = scores[key]
                edge["selective_near"] = scores[key] >= policy["threshold"]
    graph["selective_near_policy"] = {
        "schema": policy["schema"],
        "threshold": policy["threshold"],
        "development_scans": len(policy["development_scans"]),
        "scope": "empirical ranking for existing near edges",
    }
