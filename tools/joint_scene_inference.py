"""Joint inference over a measured voxel graph and the objects supporting each voxel."""

import numpy as np
from scipy.sparse import csr_matrix

STRUCTURAL = {
    "wall",
    "floor",
    "ceiling",
    "unknown",
    "background",
    "unlabeled",
    "unlabelled",
}
PROTECT = {
    "laptop",
    "keyboard",
    "monitor",
    "computer",
    "display",
    "screen",
    "laptop screen",
    "curtain",
    "window",
    "door",
    "blinds",
}


def _normalize(a):
    return a / np.maximum(a.sum(axis=1, keepdims=True), 1e-6)


def _hist(a, b, n, m):
    return (
        np.bincount(a.astype("i8") * m + b, minlength=n * m).reshape(n, m).astype("f4")
    )


def infer_graph(vertices, vocabulary, data, *, steps=4):
    """Pass messages between surfaces and whole objects. Scores are relative support."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("At least one graph iteration is required")
    w = vertices["semantic_id"]
    ids = vertices["instance_id"]
    cells = data["inverse"]
    count = len(data["xyz"])
    if len(w) != len(cells) or not len(w) or cells.min() < 0 or cells.max() >= count:
        raise ValueError("Grid does not match measured points")
    if w.min() < 0 or not set(map(str, np.unique(w))) <= set(vocabulary):
        raise ValueError("Unknown open-map term")
    owners, it = np.unique(np.maximum(ids, 0), return_inverse=True)
    it = it.ravel()
    width = max(map(int, vocabulary)) + 1
    if width > 4096:
        raise ValueError("Compact vocabulary IDs are required")
    base = _normalize(_hist(cells, w, count, width))
    object_hist = _hist(it, w, len(owners), width)
    obj = _normalize(object_hist)
    obj[owners == 0] = 0
    # Bipartite membership retains competing surfaces in the same voxel.
    inc = csr_matrix(((ids > 0).astype("f4"), (cells, it)), shape=(count, len(owners)))
    inc.eliminate_zeros()
    weight = inc.sum(axis=1).A1.clip(min=1)
    inc = inc.multiply((1 / weight)[:, None]).tocsr()
    loc = np.arange(count)
    camera = np.zeros_like(base)
    indep = np.zeros_like(base)
    for bank in ("old", "ind", "fresh", "native"):
        native = bank == "native"
        j = data["native_cell"] if native else loc
        term = data["native_word"] if native else data[bank + "_term"]
        votes = data[bank + "_votes"]
        ratio = data[bank + "_share"]
        good = (votes > 0) & (term >= 0) & (term < width) & (ratio >= 0.56)
        conf = 1 if native else data[bank + "_prob"][good]
        score = np.minimum(1.4, 0.8 + 0.18 * votes[good]) * ratio[good] * conf
        camera[j[good], term[good]] += score
        indep[j[good], term[good]] += score >= 0.45
    l = data["edge_i"]
    r = data["edge_j"]
    if len(l) != len(r) or (
        len(l) and (min(l.min(), r.min()) < 0 or max(l.max(), r.max()) >= count)
    ):
        raise ValueError("Invalid graph edges")
    rgb = data["rgb"].astype("f4")
    offset = rgb[l] - rgb[r]
    similarities = np.exp(
        -np.einsum("ij,ij->i", offset, offset) / 3100 - (data["distance"] / 0.074) ** 2
    )
    # Penalize crossing a boundary between two measured physical objects.
    cell_owner = np.asarray(inc.argmax(axis=1)).ravel()
    overlap = inc.getnnz(axis=1) > 0
    similarities *= np.where(
        overlap[l] & overlap[r] & (cell_owner[l] != cell_owner[r]), 0.12, 1
    )
    graph = csr_matrix((similarities, (l, r)), shape=(count, count))
    graph = graph + graph.T
    graph = graph.multiply(1 / np.maximum(graph.sum(axis=1).A, 0.4)).tocsr()
    fixed = 1.35 * base + 0.83 * camera
    beliefs = _normalize(fixed)
    for _ in range(steps):
        message = graph @ beliefs
        context = 0.73 * obj + 0.27 * _normalize(inc.T @ beliefs)
        beliefs = _normalize(fixed + 1.5 * message + 1.45 * (inc @ context))
    # Compare the best graph label with the original per-vertex label.
    top = beliefs.argmax(1)
    target = top[cells]
    sel = (target != w) & (vertices["grounded_name_id"] <= 0)
    protected = [int(k) for k, v in vocabulary.items() if v.strip().lower() in PROTECT]
    basics = [int(k) for k, v in vocabulary.items() if v.strip().lower() in STRUCTURAL]
    sel &= (
        ~np.isin(w, protected) & ~np.isin(target, protected) & ~np.isin(target, basics)
    )
    j = np.flatnonzero(sel)
    a = cells[j]
    t = target[j]
    before = w[j]
    valid = (ids[j] > 0) & (obj[it[j], t] >= 0.65) & (obj[it[j], before] < 0.19)
    j = j[valid]
    a = a[valid]
    t = t[valid]
    before = before[valid]
    return {
        "index": j,
        "word": t,
        "confidence": beliefs[a, t],
        "delta": beliefs[a, t] - beliefs[a, before],
        "spatial": message[a, t],
        "against": camera[a, before],
        "support": camera[a, t],
        "votes": indep[a, t],
        "purity": obj[it[j], t],
        "plane": (data["wall_plane"] | data["floor_plane"])[a],
        "background": np.isin(before, basics),
        "neighbors": graph.nnz // 2,
    }


def choose_terms(words, evidence, policy):
    a = evidence
    if policy == "coherent":
        fragment = (
            ~a["background"]
            & (a["purity"] >= 0.85)
            & (a["spatial"] > 0.55)
            & (a["votes"] > 0)
        )
        repeated = (
            (a["votes"] >= 2)
            & (a["spatial"] >= 0.50)
            & (a["delta"] > 0.15)
            & ~a["plane"]
        )
        use = (fragment | repeated) & (a["against"] == 0)
    elif policy == "full":
        use = (
            (a["votes"] >= 1)
            & (a["spatial"] >= 0.38)
            & (a["delta"] > 0.05)
            & (a["against"] < 0.45)
        )
    elif policy == "voted":
        use = (
            (a["votes"] >= 2)
            & (a["against"] == 0)
            & (a["spatial"] >= 0.50)
            & (a["delta"] > 0.15)
            & ~a["plane"]
        )
    elif policy == "fragments":
        use = (
            ~a["background"]
            & (a["purity"] >= 0.85)
            & (a["spatial"] > 0.55)
            & (a["against"] == 0)
            & (a["votes"] > 0)
        )
    elif policy == "strong":
        use = (
            (a["votes"] >= 2)
            & (a["purity"] >= 0.8)
            & (a["against"] == 0)
            & (a["spatial"] >= 0.65)
            & ~a["plane"]
            & (a["confidence"] >= 0.68)
        )
    else:
        raise ValueError("Unknown evidence policy")
    result = words.copy()
    result[a["index"][use]] = a["word"][use]
    for code in np.setdiff1d(np.unique(words), np.unique(result)):
        result[words == code] = code
    return result
