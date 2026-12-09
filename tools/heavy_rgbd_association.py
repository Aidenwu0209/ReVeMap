"""Extend a physically observed object only along nearby same-name surfaces and existing native associations."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from surface_graph import grouped_mode

BACKGROUND = {
    "floor",
    "wall",
    "ceiling",
    "unknown",
    "unlabeled",
    "unlabelled",
    "void",
    "otherfurniture",
    "other furniture",
    "",
}


def extend(vertices, words, classes, geometry, cut):
    ids = vertices["instance_id"]
    native = vertices["native_source_instance_id"]
    iv = geometry["inverse"]
    xyz, rgb = geometry["xyz"], geometry["rgb"]
    n = len(xyz)
    out = ids.copy()
    old = vertices["semantic_id"]
    mode, count = grouped_mode(iv, words, n)
    purity = count / geometry["occupancy"]
    vocab = np.array(
        [
            classes.get(str(i), "").casefold().strip() not in BACKGROUND
            for i in range(max(map(int, classes)) + 1)
        ]
    )
    strong = (ids > 0) & (words == mode[iv]) & (old == words)
    co, win = grouped_mode(iv[strong], ids[strong], n)
    pos = np.bincount(iv[strong], minlength=n)
    seed = (win >= 2) & (win >= 0.87 * pos) & (purity >= 0.70) & vocab[mode]
    # Derive native-ID to physical-ID correspondences separately in the two registered branch maps.
    expected = np.full(len(ids), -1, "i4")
    for lo, hi in [(0, cut), (cut, len(ids))]:
        if hi <= lo:
            continue
        ns = native[lo:hi]
        ws = words[lo:hi]
        oi = ids[lo:hi]
        known = ns > 0
        if not known.any():
            continue
        feature = ns.astype("i8") * len(vocab) + ws
        keys, groups = np.unique(feature, return_inverse=True)
        groups = groups.ravel()
        use = known & (oi > 0) & (ws == old[lo:hi])
        best, num = grouped_mode(groups[use], oi[use], len(keys))
        total = np.bincount(groups[use], minlength=len(keys))
        reliable = (num >= 35) & (num >= 0.90 * total)
        reg = known & reliable[groups]
        expected[lo:hi][reg] = best[groups[reg]]
    cell_owner = np.zeros(n, "i4")
    distance = np.full(n, np.inf, "f4")
    unanimous = np.zeros(n, bool)
    for sem in np.unique(mode[seed]):
        cells = np.flatnonzero((mode == sem) & (purity >= 0.64))
        anchors = np.flatnonzero(seed[cells])
        if len(anchors) < 3 or len(cells) < 5:
            continue
        tree = cKDTree(xyz[cells])
        d, j = tree.query(xyz[cells], k=np.arange(1, min(14, len(cells)) + 1))
        rr, cc = np.nonzero((d > 0.001) & (d < 0.115))
        a, b = cells[rr], cells[j[rr, cc]]
        dc = np.abs(rgb[a] - rgb[b]).mean(1)
        ok = dc < 42
        edge = d[rr, cc][ok] * (1 + (dc[ok] / 29) ** 2)
        graph = coo_matrix(
            (edge, (rr[ok], j[rr[ok], cc[ok]])), shape=(len(cells), len(cells))
        ).tocsr()
        g, _, source = dijkstra(
            graph,
            directed=False,
            indices=anchors,
            min_only=True,
            return_predecessors=True,
            limit=0.23,
        )
        used = np.flatnonzero(np.isfinite(g))
        chosen = co[cells[source[used]]]
        cell_owner[cells[used]] = chosen
        distance[cells[used]] = g[used]
        dt, at = cKDTree(xyz[cells[anchors]]).query(
            xyz[cells[used]], k=np.arange(1, min(5, len(anchors)) + 1)
        )
        near = dt < 0.13
        ag = co[cells[anchors[at]]] == chosen[:, None]
        unanimous[cells[used]] = (near.sum(1) >= 2) & np.all(~near | ag, axis=1)
    proposed = cell_owner[iv]
    fine = vocab[words] & (words == mode[iv])
    take = (ids <= 0) & (proposed > 0) & fine & unanimous[iv]
    compatible = (expected == proposed) & (distance[iv] <= 0.19)
    # With no native correspondence, accept only an immediate, measured and internally consistent surface.
    direct = (
        (geometry["votes"][iv] >= 1)
        & (geometry["term"][iv] == words)
        & (geometry["prob"][iv] >= 0.72)
        & (geometry["share"][iv] >= 0.84)
    )
    close = (expected < 0) & (distance[iv] < 0.063) & (purity[iv] >= 0.87) & direct
    take &= compatible | close
    out[take] = proposed[take]
    assert np.all(np.isin(np.unique(out), np.unique(ids))) and np.array_equal(
        ids[ids > 0], out[ids > 0]
    )
    return out


def compatible_owner(vertices, classes, proposed):
    old = vertices["semantic_id"]
    ids = vertices["instance_id"]
    change = old != proposed
    if not change.any():
        return proposed
    terms = np.array(
        [
            classes.get(str(i), "").strip().casefold()
            for i in range(max(map(int, classes)) + 1)
        ]
    )
    k = len(terms)
    struct = np.isin(terms, ["floor", "wall", "ceiling"])
    _, own = np.unique(ids, return_inverse=True)
    own = own.ravel()
    original = np.bincount(
        own.astype("i8") * k + old, minlength=(int(own.max()) + 1) * k
    ).reshape(-1, k)
    totals = original.sum(1)
    j = np.flatnonzero(change)
    o = own[j]
    target = proposed[j]
    n = original[o, target]
    # Tiny cross-category fragments generate separate panoptic hypotheses on the same positive ID.
    allowed = (n >= 30) & ((n >= 0.12 * totals[o]) | ((ids[j] <= 0) & (n >= 150)))
    # A structural label carries a single surface hypothesis independent of the object ID.
    allowed |= struct[target] & (original.sum(0)[target] >= 60)
    result = old.copy()
    result[j[allowed]] = target[allowed]
    return result
