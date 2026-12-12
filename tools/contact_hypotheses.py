"""Agreement over surface and endpoint hypotheses, without relabeling a map."""

from copy import deepcopy
from itertools import product
from math import isfinite
from numbers import Integral

import numpy as np
from pose_pipeline.scene_graph import _validate_graph, query_graph
from scipy.spatial import cKDTree


def endpoint_candidates(counts):
    """Keep a well-supported single endpoint or a small set covering a split vote.

    Counts include unmatched samples at ID zero. Never turn a weak detection into
    a positive by silently dropping missing observations from the denominator.
    """
    if any(
        not isinstance(i, Integral) or not isinstance(n, Integral) or i < 0 or n < 0
        for i, n in counts.items()
    ):
        raise ValueError("Expected counts indexed by nonnegative IDs")
    n = sum(int(c) for c in counts.values())
    order = sorted(
        (int(i) for i in counts if i > 0 and counts[i] >= 9),
        key=lambda i: (-counts[i], i),
    )
    if not order:
        return ()
    if counts[order[0]] >= 0.55 * n:
        return (order[0],)
    if (
        2 <= len(order) <= 3
        and sum(counts[i] for i in order) >= 0.90 * n
        and min(counts[i] for i in order) >= 0.15 * n
    ):
        return tuple(order)
    return ()


def query_agreement(graph, source_counts, target_counts, relation):
    """Return True or False only for unanimous graph answers, otherwise None.

    A negative answer means that no candidate pair has an edge. Missing
    endpoints, unresolved votes, and contradictory evidence all return None.
    """
    if relation not in ("near", "above", "supported_by"):
        raise ValueError("Unsupported relation")
    ids = _validate_graph(graph)
    src = endpoint_candidates(source_counts)
    dst = endpoint_candidates(target_counts)
    if not src or not dst or set(src).intersection(dst):
        return None
    if (set(src) | set(dst)) - set(ids):
        return None
    if relation != "near" and graph["world_up"] is None:
        return None
    # A graph filter can withhold one of the plausible near edges. A mixed
    # answer does not identify which fragment was actually observed.
    answers = {
        a in query_graph(graph, relation=relation, reference_id=b)["endpoint_ids"]
        for a, b in product(src, dst)
    }
    return answers.pop() if len(answers) == 1 else None


def _core(points):
    """Independent 4 cm cells, retaining typical observed points in a dense region."""
    j = np.unique(np.floor(points / 0.04).astype(np.int64), axis=0, return_index=True)[
        1
    ]
    p = points[j]
    d = cKDTree(p).query(p, k=[4], distance_upper_bound=0.10)[0].ravel()
    lo, hi = np.quantile(p, [0.02, 0.98], axis=0)
    keep = (d < 0.10) & np.all((p >= lo - 0.025) & (p <= hi + 0.025), axis=1)
    return p[keep] if keep.sum() >= max(0.35 * len(p), 5) else p


def corroborate_near(graph, xyz, endpoints):
    """Confirm candidate near edges against a second, trimmed surface estimate.

    A second pass applies only to existing metric near hypotheses. A measured
    support contact is sufficient evidence even if the object's small footprint
    would otherwise fail the minimum cell requirement. No new nodes are created.
    """
    nodes = _validate_graph(graph)
    p = np.asarray(xyz)
    ids = np.asarray(endpoints)
    if (
        ids.ndim != 1
        or p.shape != (ids.size, 3)
        or not np.isfinite(p).all()
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
    ):
        raise ValueError("Expected finite positions in metres and nonnegative IDs")
    radius = float(graph["parameters"]["near_m"])
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Invalid near radius")
    order = np.argsort(ids, kind="stable")
    values, idx, cnt = np.unique(ids[order], return_counts=True, return_index=True)
    lookup = {
        int(k): order[i : i + n] for k, i, n in zip(values, idx, cnt) if int(k) in nodes
    }
    cache = {}

    def surface(k):
        if k not in cache:
            points = _core(p[lookup[k]])
            cache[k] = (points, cKDTree(points))
        return cache[k]

    result = deepcopy(graph)
    support = {
        frozenset([e["source"], e["target"]])
        for e in result["edges"]
        if e["relation"] == "supported_by"
    }
    kept = []
    dropped = []
    for e in result["edges"]:
        a, b = e["source"], e["target"]
        if (
            e["relation"] != "near"
            or frozenset([a, b]) in support
            or a not in lookup
            or b not in lookup
        ):
            kept.append(e)
            continue
        small, large = sorted([a, b], key=lambda i: (len(surface(i)[0]), i))
        first = surface(small)[0]
        second, tree = surface(large)
        d, neighbors = tree.query(
            first, k=min(3, len(second)), distance_upper_bound=radius
        )
        d = d.reshape(len(first), -1)
        cells = int((d[:, 0] < radius).sum())
        gap = float(d[:, 0].min())
        unique = len(np.unique(neighbors[neighbors < len(second)]))
        proof = {
            "core_cells": cells,
            "other_cells": unique,
            "core_gap_m": gap if isfinite(gap) else None,
        }
        if gap < radius - min(0.04, 0.1 * radius) and cells >= 4 and unique >= 3:
            e.update(proof)
            kept.append(e)
        else:
            dropped.append(dict(source=a, target=b, **proof))
    result["edges"] = kept
    result["near_review"] = {
        "withheld": dropped,
        "cell_size_m": 0.04,
        "minimum_cells": 4,
    }
    _validate_graph(result)
    return result


def answer_counts(graph, source, target, relation):
    """Answer a query from sparse endpoint counts. Vote ID zero means unbound."""

    def deserialize(counts):
        if not isinstance(counts, dict) or not all(
            isinstance(k, str) and k.isdecimal() and str(int(k)) == k for k in counts
        ):
            raise ValueError("Vote keys must be decimal ID strings")
        if any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError("Votes must be nonnegative integer counts")
        return {int(k): n for k, n in counts.items()}

    a, b = deserialize(source), deserialize(target)
    return {
        "source_candidates": list(endpoint_candidates(a)),
        "target_candidates": list(endpoint_candidates(b)),
        "relation": relation,
        "answer": query_agreement(graph, a, b, relation),
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument(
        "queries",
        type=Path,
        help="List of source_counts, target_counts and relation records",
    )
    args = parser.parse_args()
    g = json.loads(args.graph.read_bytes())
    questions = json.loads(args.queries.read_bytes())
    print(
        json.dumps(
            [
                answer_counts(g, q["source_counts"], q["target_counts"], q["relation"])
                for q in questions
            ],
            indent=2,
        )
    )
