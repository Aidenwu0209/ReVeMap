"""Local surface segmentation with existing object IDs as fixed random-walk seeds."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

STRUCTURE = {
    "",
    "wall",
    "floor",
    "ceiling",
    "unknown",
    "void",
    "background",
    "unlabeled",
    "unlabelled",
    "unclassified",
}


def _diffuse(xyz, rgb, owner, seed, query, rounds):
    """Evolve only unowned nodes, clamping measured foreground contacts on every step."""
    tree = cKDTree(xyz[seed])
    d, nn = tree.query(xyz[query], k=12, distance_upper_bound=0.15)
    valid = nn < len(seed)
    nn = seed[np.minimum(nn, len(seed) - 1)]
    delta = np.linalg.norm(rgb[nn] - rgb[query, None], axis=2)
    same = valid & (delta < 100)
    w = np.where(same, np.exp(-((d / 0.050) ** 2) - (delta / 62) ** 2), 0.0)
    choose = np.argmax(w, axis=1)
    candidate = owner[nn[np.arange(len(query)), choose]]
    active = (d[:, 0] < 0.15) & (w.sum(axis=1) > 1e-5)
    if not np.any(active):
        return None
    j = query[active]
    nn, d, delta, w, candidate = (a[active] for a in (nn, d, delta, w, candidate))
    support = owner[nn] == candidate[:, None]
    direct = (support * w).sum(axis=1)
    opposed = ((~support) * w).sum(axis=1)
    # Search per physical object, including competitors behind a dense foreground.
    rival = np.full(len(j), np.inf)
    for ident in np.unique(candidate):
        alt = seed[owner[seed] != ident]
        if len(alt):
            which = candidate == ident
            rival[which] = cKDTree(xyz[alt]).query(
                xyz[j[which]], k=1, distance_upper_bound=0.22
            )[0]
    k = min(len(j), 16)
    ds, ix = cKDTree(xyz[j]).query(
        xyz[j], k=np.arange(1, k + 1), distance_upper_bound=0.060
    )
    safe = np.minimum(ix, len(j) - 1)
    colors = np.linalg.norm(rgb[j[safe]] - rgb[j, None], axis=2)
    weights = np.exp(-((ds / 0.036) ** 2) - (colors / 54) ** 2)
    weights[(ix >= len(j)) | (safe == np.arange(len(j))[:, None])] = 0.0
    denominator = direct + opposed + weights.sum(axis=1) + 0.15
    # Conflicting seed labels do not exchange probability.
    weights[candidate[safe] != candidate[:, None]] = 0.0
    trans = csr_matrix(
        (weights.ravel(), safe.ravel(), np.arange(0, len(j) * k + 1, k)),
        shape=(len(j), len(j)),
    )
    prob = np.zeros(len(j))
    for _ in range(rounds):
        prob = (direct + trans.dot(prob)) / denominator
    contacts = (support & (d < 0.075) & (delta < 70)).sum(axis=1)
    return j, candidate, prob, contacts, rival, d[:, 0], direct, opposed


def proposals(vertices, classes, *, rounds=12):
    """Return candidate graph scores on the measured prefix. The input is never mutated."""
    if rounds < 1:
        raise ValueError("Expected positive diffusion rounds")
    xyz = np.column_stack([vertices[k] for k in "xyz"])
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")]).astype("f4")
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite coordinates")
    owner = vertices["instance_id"]
    term = vertices["semantic_id"]
    eligible = (owner <= 0) & (vertices["grounded_name_id"] <= 0)
    result = []
    for t in np.unique(term[eligible]):
        name = classes[str(t)].strip().casefold()
        if name in STRUCTURE:
            continue
        ix = np.flatnonzero(term == t)
        query = ix[eligible[ix]]
        seed = ix[owner[ix] > 0]
        if len(seed) < 12:
            continue
        found = _diffuse(xyz, rgb, owner, seed, query, rounds)
        if found is not None:
            result.append(np.column_stack(found))
    return np.concatenate(result) if result else np.empty((0, 8))


def select(rows, *, min_confidence=0.65, distance=0.060, contacts=4):
    """Reject weak, extrapolated, or ambiguous assignments."""
    j, oid, prob, count, rival, nearest, direct, opposed = rows.T
    use = (prob >= min_confidence) & (count >= contacts) & (nearest <= distance)
    use &= (rival >= nearest + 0.05) & (opposed < 0.02) & (direct >= 0.12)
    return np.column_stack([j[use], oid[use]]).astype("i4")


def stable_contacts(v, classes):
    """Veto nearby competitors and mixed parent objects on unowned foreground."""
    rows = proposals(v, classes)
    j, o = select(rows, min_confidence=0.4, distance=0.070, contacts=3).T
    w = v["semantic_id"]
    ids = v["instance_id"]
    src = v["native_source_semantic_id"]
    original = v["native_source_instance_id"]
    xyz = np.column_stack([v[k] for k in "xyz"])
    out = np.zeros(len(j), bool)
    for t, k in np.unique(np.column_stack([w[j], o]), axis=0):
        which = (w[j] == t) & (o == k)
        points = j[which]
        anchor = np.flatnonzero((w == t) & (ids == k))
        if len(anchor) < 128:
            continue
        src_anchor = src[anchor]
        terms, hist = np.unique(src_anchor[src_anchor > 0], return_counts=True)
        if not len(hist):
            continue
        majority = terms[hist.argmax()]
        if hist.max() < 0.40 * len(anchor):
            continue
        direct = (src[points] == majority) & (v["confidence"][points] >= 0.20)
        orig = original[anchor]
        orig_hist = np.unique(orig[orig > 0], return_counts=True)[1]
        if not len(orig_hist):
            continue
        pure = orig_hist.max() >= 0.5 * orig_hist.sum()
        related = (original[points] <= 0) | np.isin(original[points], orig)
        alt = np.flatnonzero((w == t) & (ids > 0) & (ids != k))
        separation = np.full(len(points), np.inf)
        if len(alt):
            separation = cKDTree(xyz[alt]).query(
                xyz[points], distance_upper_bound=0.35
            )[0]
        out[which] = direct & related & pure & (separation > 0.18)
    return np.column_stack([j[out], o[out], w[j[out]]]).astype("i4")


def recover_edges(v, cl, grid, plane, masks, fresh):
    """Only change unowned background when two independent views and object geometry agree."""
    if len(v) < 50:
        return np.empty((0, 3), "i4")
    if (
        grid["inverse"].shape != (len(v),)
        or grid["inverse"].dtype.kind not in "iu"
        or plane.ndim != 1
        or plane.dtype.kind != "b"
        or np.any((grid["inverse"] < 0) | (grid["inverse"] >= len(plane)))
    ):
        raise ValueError("Incompatible grid or structural anchors")
    if any(fresh[k].shape != plane.shape for k in ("term", "votes", "share")):
        raise ValueError("Incompatible independent camera bank")
    pairs = masks["pairs"]
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 3
        or pairs.dtype.kind not in "iu"
        or np.any((pairs[:, 0] < 0) | (pairs[:, 0] >= len(v)))
    ):
        raise ValueError("Invalid mask proposals")
    if any(
        masks[k].shape != (len(pairs),) or masks[k].dtype.kind not in "iu"
        for k in ("votes", "seen")
    ) or np.any(masks["votes"] > masks["seen"]):
        raise ValueError("Invalid mask support")
    w = v["semantic_id"]
    i = v["instance_id"]
    j, o, t = masks["pairs"].T
    code = [int(k) for k, nm in cl.items() if nm.lower().strip() in STRUCTURE]
    c = grid["inverse"][j]
    ok = (i[j] <= 0) & np.isin(w[j], code) & (v["grounded_name_id"][j] <= 0) & ~plane[c]
    ok &= (
        (masks["votes"] > masks["seen"] // 2)
        & (fresh["term"][c] == t)
        & (fresh["share"][c] >= 0.7)
        & (fresh["votes"][c] >= 1)
    )
    ok &= (o > 0) & ~np.isin(t, code)
    j, o, t = [x[ok] for x in [j, o, t]]
    if not len(j):
        return np.empty((0, 3), "i4")
    xyz = np.column_stack([v[k] for k in "xyz"])
    rgb = np.column_stack([v[k] for k in ["red", "green", "blue"]]).astype("f4")
    d, nb = cKDTree(xyz).query(xyz[j], k=50)
    delta = np.linalg.norm(rgb[nb] - rgb[j, None], axis=2)
    affinity = np.exp(-((d / 0.050) ** 2) - (delta / 44) ** 2)
    affinity[:, 0] = 0
    target = (i[nb] == o[:, None]) & (w[nb] == t[:, None])
    rival = (i[nb] > 0) & (i[nb] != o[:, None])
    weighted = (affinity * target).sum(axis=1) / np.maximum(1e-8, affinity.sum(axis=1))
    candidate = ((affinity * target).sum(axis=1) > 2) & (
        (affinity * rival).sum(axis=1) < 0.50
    )
    # Require bidirectional support across the candidate without crossing a narrow surface edge.
    unit = (xyz[nb] - xyz[j, None]) / np.maximum(0.001, d[:, :, None])
    center = np.linalg.norm(
        np.einsum("ijk,ij->ik", unit, affinity * target), axis=1
    ) / np.maximum(1e-8, (affinity * target).sum(axis=1))
    candidate &= center < 0.72
    tangent = xyz[nb] - xyz[j, None]
    rms = np.sqrt(
        np.maximum(
            0,
            np.linalg.eigvalsh(np.einsum("ijk,ijl->ikl", tangent, tangent) / 50.0)[
                :, 0
            ],
        )
    )
    candidate &= (weighted >= 0.42) & (rms > 0.008)
    interior = np.zeros(len(j), "f4")
    pressure = np.full(len(j), np.inf)
    for a, b in np.unique(np.column_stack([o[candidate], t[candidate]]), axis=0):
        sel = (o == a) & (t == b) & candidate
        coords = xyz[(i == a) & (w == b)]
        if len(coords) < 100:
            continue
        axes = np.linalg.eigh(np.cov(coords.T))[1]
        vals = coords @ axes
        extend = xyz[j[sel]] @ axes
        quantile = np.column_stack(
            [np.searchsorted(np.sort(vals[:, k]), extend[:, k]) for k in range(3)]
        ) / len(coords)
        interior[sel] = np.minimum(quantile, 1 - quantile).min(axis=1)
        pressure[sel] = np.sum(masks["pairs"][:, 1] == a) / len(coords)
    pick = candidate & (interior > 0.025) & (pressure < 0.12)
    result = np.column_stack([j[pick], o[pick], t[pick]])
    if len(result):
        _, first, counts = np.unique(
            result[:, 0], return_index=True, return_counts=True
        )
        result = result[first[counts == 1]]
        after = w.copy()
        after[result[:, 0]] = result[:, 2]
        missing = np.setdiff1d(np.unique(w), np.unique(after))
        result = result[~np.isin(w[result[:, 0]], missing)]
    return result.astype("i4")


def ambiguity_mask(v, j, assign):
    """Never attach opposing fragments of a single unclaimed component to different objects."""
    xyz = np.column_stack([v[k] for k in "xyz"])
    w = v["semantic_id"]
    owner = v["instance_id"]
    safe = np.ones(len(j), bool)
    coverage = np.ones(len(j))
    for t in np.unique(w[j]):
        indices = np.flatnonzero(w[j] == t)
        raw = np.flatnonzero((w == t) & (owner <= 0))
        _, unique, inv = np.unique(
            np.floor(xyz[raw] / 0.018).astype("i4"),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        inverse = inv.ravel()
        edges = cKDTree(xyz[raw[unique]]).query_pairs(0.064, output_type="ndarray")
        graph = csr_matrix(
            (np.ones(len(edges), "u1"), (edges[:, 0], edges[:, 1])),
            shape=(len(unique), len(unique)),
        )
        _, labels = connected_components(graph, directed=False)
        components = labels[inverse]
        sizes = np.bincount(components)
        target = components[np.searchsorted(raw, j[indices])]
        for group in np.unique(target):
            subset = indices[target == group]
            coverage[subset] = len(subset) / sizes[group]
            if len(np.unique(assign[subset])) > 1:
                safe[subset] = False
    return safe, coverage


def refine(
    vertices,
    classes,
    *,
    edge_inputs=None,
    assign_foreground=False,
    guard_components=True,
    min_component_coverage=0.16,
):
    """Return a sparse patch in the measured vertex order without propagating fresh assignments."""
    valid = set(classes)
    if not set(map(str, np.unique(vertices["semantic_id"]))) <= valid:
        raise ValueError("Unknown map name")
    if not assign_foreground and edge_inputs is None:
        raise ValueError("Request at least one local review")
    results = []
    if assign_foreground:
        contacts = stable_contacts(vertices, classes)
        if guard_components:
            if not 0 <= min_component_coverage <= 1:
                raise ValueError("Invalid coverage threshold")
            safe, fraction = ambiguity_mask(vertices, contacts[:, 0], contacts[:, 1])
            contacts = contacts[safe & (fraction >= min_component_coverage)]
        results.append(contacts)
    if edge_inputs is not None:
        results.append(recover_edges(vertices, classes, **edge_inputs))
    p = np.concatenate(results)
    if len(np.unique(p[:, 0])) != len(p):
        raise ValueError("Two competing corrections for one measurement")
    j, owner, word = p[np.argsort(p[:, 0])].T
    return {
        "index": j,
        "old": vertices["instance_id"][j],
        "old_word": vertices["semantic_id"][j],
        "instance_id": owner,
        "semantic_id": word,
    }
