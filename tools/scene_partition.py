"""Solve a whole-scene partition over surface, object and co-observation edges."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from consensus_instance_review import PROTECTED
from physical_owner_hypotheses import observe
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def _key(a, b):
    return int(min(a, b)), int(max(a, b))


def joint_partition(costs, apart):
    """Keep clusters transitive. Absent edges prohibit joining through a third object."""
    edges = sorted(pair for pair, x in costs.items() if x > 0 and pair not in apart)
    if not edges:
        return []
    lookup = {p: k for k, p in enumerate(edges)}
    net = defaultdict(set)
    for i, j in edges:
        net[i].add(j)
        net[j].add(i)
    rows = []
    for i in sorted(net):
        for a, b in combinations(sorted(net[i]), 2):
            row = {lookup[_key(i, a)]: 1.0, lookup[_key(i, b)]: 1.0}
            if _key(a, b) in lookup:
                row[lookup[_key(a, b)]] = -1.0
            rows.append(row)
    if not rows:
        return edges
    ix = [(r, k, w) for r, t in enumerate(rows) for k, w in t.items()]
    row, col, vals = zip(*ix)
    mat = csr_matrix((vals, (row, col)), shape=(len(rows), len(edges)))
    out = milp(
        -np.array([costs[e] for e in edges]),
        integrality=np.ones(len(edges)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(mat, -np.inf, 1),
    )
    if not out.success:
        raise RuntimeError(out.message)
    return [pair for pair, val in zip(edges, out.x) if val > 0.5]


def build_scene_graph(v, classes, data, labels, records, contacts, separate):
    """Use every observed owner to derive context, even if it cannot change identity."""
    w = v["semantic_id"]
    oid = v["instance_id"]
    owners, idx = np.unique(np.maximum(oid, 0), return_inverse=True)
    idx = idx.ravel()
    width = max(map(int, classes)) + 1
    hist = np.bincount(
        idx.astype("i8") * width + w, minlength=len(owners) * width
    ).reshape(len(owners), width)
    mode = hist.argmax(1)
    support = hist.sum(1)
    cells = data["inverse"]
    xyz = data["xyz"]
    n = len(xyz)
    measured = csr_matrix(
        (np.ones(len(idx), dtype="f4"), (cells, idx)), shape=(n, len(owners))
    )
    measured.data[:] = 1
    shared = (measured.T @ measured).toarray()
    e = data["edge_i"]
    f = data["edge_j"]
    d = data["distance"]
    dist = (d < 0.084).astype("f4")
    adj = csr_matrix((dist, (e, f)), shape=(n, n))
    contact = (measured.T @ (adj @ measured)).toarray()
    contact += contact.T.copy()
    surface = contact + shared * 2
    np.fill_diagonal(surface, 0)
    surface[:, owners <= 0] = 0
    surface[owners <= 0, :] = 0
    # Normalized attachment to other physical objects is distinct from proximity.
    related = surface >= 5
    counts = defaultdict(lambda: [0, 0, 0, 0])
    apart = {_key(a, b) for a, b, votes in separate if votes > 0}
    obs = observe(labels, records, contacts)
    for (a, b), r in obs.items():
        k = _key(labels[a - 1, 1], labels[b - 1, 1])
        if r[-1] or r[-2] or len(r[-3]) >= 2:
            apart.add(k)
        counts[k] = [len(r[1] | r[2]), len(r[3] - r[-3]), len(r[-3]), len(r[1])]
    lock = set(oid[v["grounded_name_id"] > 0])
    deny = PROTECTED | {
        "display",
        "wall",
        "floor",
        "ceiling",
        "unknown",
        "unlabeled",
        "unlabelled",
        "background",
    }
    order = np.argsort(idx, kind="stable")
    chunks = np.split(order, np.cumsum(support)[:-1])
    sets = {}
    lookup = {}
    for a, i in enumerate(owners):
        if i <= 0 or i in lock or classes[str(mode[a])].lower().strip() in deny:
            continue
        if hist[a, mode[a]] < max(12, 0.84 * support[a]):
            continue
        sel = chunks[a]
        sel = sel[w[sel] == mode[a]]
        sets[a] = sel
        lookup[a] = np.unique(cells[sel])
    pairs = []
    for a, b in combinations(sets, 2):
        if mode[a] != mode[b] or surface[a, b] < 3:
            continue
        if support[a] > support[b]:
            a, b = b, a
        key = _key(owners[a], owners[b])
        if key in apart:
            continue
        co, smooth, gap, native = counts[key]
        if gap:
            continue
        left = lookup[a]
        right = lookup[b]
        dist, j = cKDTree(xyz[right]).query(xyz[left])
        close = dist < 0.10
        if not close.any():
            continue
        rgb = data["rgb"].astype("f4", copy=False)
        diff = np.median(np.abs(rgb[left[close]] - rgb[right[j[close]]]).mean(1))
        box = xyz[right]
        inside = (
            ((xyz[left] >= box.min(0) - 0.06) & (xyz[left] <= box.max(0) + 0.06))
            .all(1)
            .mean()
        )
        neighbors = related[a] | related[b]
        neighbors[[a, b]] = False
        clique = (related[a] & related[b]) & neighbors
        common = int(clique.sum())
        union = int(neighbors.sum())
        ca = v["native_source_instance_id"][sets[a]]
        cb = v["native_source_instance_id"][sets[b]]
        raw, cnt = np.unique(cb[cb > 0], return_counts=True)
        original = np.isin(ca, raw[cnt >= max(6, 0.02 * len(cb))]).mean()
        pairs.append(
            {
                "source": int(owners[a]),
                "target": int(owners[b]),
                "word": int(mode[a]),
                "small": int(support[a]),
                "large": int(support[b]),
                "color": float(diff),
                "coverage": float(close.mean()),
                "overlap": float(shared[a, b] / len(left)),
                "inside": float(inside),
                "common": common,
                "union": union,
                "ancestry": float(original),
                "co": co,
                "native": native,
                "smooth": smooth,
            }
        )
    return (
        pairs,
        apart,
        {
            "nodes": int((owners > 0).sum()),
            "contacts": int(related.sum() // 2),
            "distinct": len(apart),
        },
    )


def select_partition(v, pairs, apart, policy):
    costs = {}
    for r in pairs:
        x = r["coverage"]
        q = r["overlap"]
        d = r["color"]
        u = r["inside"]
        frac = r["small"] / r["large"]
        co = r["co"]
        sm = r["smooth"]
        origin = r["ancestry"]
        context = r["common"] / max(r["union"], 1)
        if d > 48:
            continue
        aligned = x >= 0.48 and u >= 0.60 and q >= 0.10
        fragments = x >= 0.81 and u > 0.82 and d <= 25 and frac < 0.22
        witnessed = (
            (co >= 2 or sm >= 3 or (co >= 1 and sm >= 1))
            and x >= 0.25
            and (u >= 0.35 or origin > 0.48)
        )
        score = (
            2 * x
            + 1.25 * u
            + q * 3
            + 1.5 * origin
            + min(3, co) * 0.80
            + min(4, sm) * 0.42
            - d * 0.018
            - frac
        )
        if policy != "no_context":
            score += context * 0.9
        if policy in {"supported", "ablated"}:
            # A shared open mask alone can cover two bins. Require a physical
            # boundary witness or multiple matching views of the same surface.
            measured = (
                r["native"] >= 2 or sm >= 3 or (r["native"] and sm and context >= 0.5)
            )
            shape = fragments and (q > 0.08 or d < 12)
            if policy == "ablated":
                score -= context * 0.9
            ok = (
                measured or (shape and (q > 0.2 or context >= 0.25 or d < 12))
            ) and score >= 2.75
        elif policy == "consensus":
            ok = (
                witnessed or (aligned and origin >= 0.30) or (fragments and q > 0.18)
            ) and score >= 3.8
        elif policy == "witness":
            ok = witnessed and score >= 3.7 and (origin > 0 or context > 0 or co >= 2)
        elif policy in {"joint", "no_context"}:
            ok = (witnessed or aligned or fragments) and score >= 3.65
        elif policy == "explore":
            ok = (co or sm or origin > 0.15 or q > 0.04 or fragments) and score >= 2.75
        else:
            raise ValueError("Invalid policy")
        if ok:
            costs[_key(r["source"], r["target"])] = score
    accepted = set(joint_partition(costs, apart))
    owners = v["instance_id"]
    out = owners.copy()
    redirects = {}
    for r in pairs:
        a, b = r["source"], r["target"]
        if _key(a, b) in accepted:
            redirects.setdefault(a, []).append((r["large"], b, r["word"]))
    changes = []
    for a, targets in redirects.items():
        _, b, t = max(targets)
        out[(owners == a) & (v["semantic_id"] == t)] = b
        changes.append([t, a, b])
    return out, changes
