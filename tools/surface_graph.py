"""Review measured RGB point surfaces and extend an existing object only along its own surface."""

import numpy as np
from scipy.spatial import cKDTree

UNNAMED = {"", "unknown", "unlabeled", "unlabelled", "void", "unclassified"}
ROOM = {"floor", "wall", "ceiling"}
OPENINGS = {"door", "window", "curtain", "shower curtain", "showercurtain"}


def grouped_mode(groups, values, size):
    """Most frequent compact code and its count in each occupied group."""
    if not len(groups):
        return np.zeros(size, "i4"), np.zeros(size, "i4")
    stride = int(values.max()) + 1
    keys, counts = np.unique(groups.astype("i8") * stride + values, return_counts=True)
    group, code = np.divmod(keys, stride)
    order = np.lexsort((code, -counts, group))
    first = order[np.r_[True, np.diff(group[order]) != 0]]
    mode = np.zeros(size, "i4")
    support = np.zeros(size, "i4")
    mode[group[first]] = code[first]
    support[group[first]] = counts[first]
    return mode, support


def palette_vote(code, weights, classes):
    n = len(code)
    keys = np.arange(n)[:, None] * classes + code
    mass = np.bincount(keys.ravel(), weights.ravel(), minlength=n * classes).reshape(
        n, classes
    )
    winner = mass.argmax(1)
    return winner, mass[np.arange(n), winner] / np.maximum(mass.sum(1), 1e-8)


def surface_proposals(vertices, vocabulary, native_names, primary_vertices=None):
    """Produce competing edits without changing the supplied vertices or creating instance IDs."""
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype("f4")
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")]).astype("f4")
    original = vertices["semantic_id"]
    owners = vertices["instance_id"]
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Expected a nonempty cloud with finite metric coordinates")
    split = len(xyz) if primary_vertices is None else int(primary_vertices)
    if not 0 <= split <= len(xyz):
        raise ValueError("Primary vertex count is outside the point cloud")
    words, sem = np.unique(original, return_inverse=True)
    sem = sem.ravel()
    names = [str(vocabulary[str(int(x))]).strip().casefold() for x in words]
    weak_codes = np.array([n in UNNAMED for n in names])
    structural = np.array([n in ROOM for n in names])
    fragile = np.array([n in OPENINGS for n in names])
    native = {s.strip().casefold() for s in native_names}
    free = np.array([n not in native and n not in UNNAMED for n in names])
    owner_values, oid = np.unique(np.maximum(owners, 0), return_inverse=True)
    oid = oid.ravel()
    owner_word, owner_counts = grouped_mode(oid, sem, len(owner_values))
    owner_size = np.bincount(oid, minlength=len(owner_values))
    grid = np.floor((xyz - xyz.min(0)) / 0.028).astype("i8")
    extents = grid.max(0) + 1
    if np.prod(extents.astype("f8")) >= np.iinfo(np.int64).max:
        raise ValueError("Coordinate extents exceed the metric grid")
    key = (grid[:, 0] * extents[1] + grid[:, 1]) * extents[2] + grid[:, 2]
    cells, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.ravel()
    count = len(cells)
    occupancy = np.bincount(inverse)

    def mean(values):
        return np.column_stack(
            [np.bincount(inverse, col) / occupancy for col in values.T]
        ).astype("f4")

    center = mean(xyz)
    color = mean(rgb)
    labels, support = grouped_mode(inverse, sem, count)
    purity = support / occupancy
    dominant = labels[inverse] == sem
    object_code, object_support = grouped_mode(inverse[dominant], oid[dominant], count)
    object_ratio = object_support / support
    primary = np.bincount(inverse[:split], minlength=count)
    has_first = primary > 0
    has_second = primary < occupancy
    tree = cKDTree(center)
    normals = np.zeros((count, 3), "f4")
    planar = np.zeros(count, bool)
    if count >= 6:
        k = np.arange(1, min(count, 13) + 1)
        for lo in range(0, count, 6000):
            stop = min(count, lo + 6000)
            dist, near = tree.query(center[lo:stop], k=k)
            wt = np.exp(-((dist / 0.057) ** 2)) * (dist < 0.125)
            total = wt.sum(1)
            offset = center[near] - center[lo:stop, None]
            offset -= ((wt[:, :, None] * offset).sum(1) / total[:, None])[:, None]
            cov = (
                np.einsum("nki,nkj,nk->nij", offset, offset, wt, optimize=True)
                / total[:, None, None]
            )
            ev, vec = np.linalg.eigh(cov)
            normals[lo:stop] = vec[:, :, 0]
            planar[lo:stop] = (
                ((dist < 0.095).sum(1) >= 6)
                & (ev[:, 1] > 0.000035)
                & (ev[:, 0] < 0.18 * ev[:, 1])
            )
    out = {
        k: np.zeros(count, dtype)
        for k, dtype in [
            ("word", "i4"),
            ("owner", "i4"),
            ("accept", "?"),
            ("strong", "?"),
            ("owner_ok", "?"),
            ("first", "?"),
            ("second", "?"),
        ]
    }
    support_rgb = np.zeros_like(center)
    k = np.arange(1, min(count, 34) + 1)
    batch_rows = max(1, min(4000, 2_000_000 // max(len(words), len(owner_values))))
    for lo in range(0, count, batch_rows):
        stop = min(count, lo + batch_rows)
        sl = slice(lo, stop)
        dist, near = tree.query(center[sl], k=k)
        delta = center[near] - center[sl, None]
        dc = np.abs(color[near] - color[sl, None]).mean(2)
        offset = np.abs(np.einsum("nki,ni->nk", delta, normals[sl]))
        alignment = np.abs(np.einsum("nki,ni->nk", normals[near], normals[sl]))
        valid = (
            (dist > 0.00001)
            & (dist < 0.145)
            & (dc < 58)
            & (purity[near] >= 0.72)
            & ~weak_codes[labels[near]]
        )
        valid &= ~planar[sl, None] | (
            (offset < 0.022 + 0.13 * dist) & ((~planar[near]) | (alignment > 0.73))
        )
        weight = np.exp(-((dc / 34) ** 2) - (dist / 0.086) ** 2) * valid * purity[near]
        close = dist <= 0.075
        outer = dist >= 0.038
        cw, cp = palette_vote(labels[near], weight * close, len(words))
        ow, op = palette_vote(labels[near], weight * outer, len(words))
        agree = (labels[near] == cw[:, None]) & valid
        take = agree * weight
        total = take.sum(1)
        support_rgb[sl] = (take[:, :, None] * color[near]).sum(1) / np.maximum(
            total[:, None], 1e-8
        )
        nclose = (agree & close).sum(1)
        nouter = (agree & outer).sum(1)
        accept = (
            (cw == ow)
            & (cp >= 0.77)
            & (op >= 0.68)
            & (nclose >= 3)
            & (nouter >= 4)
            & (total >= 2.2)
        )
        out["word"][sl] = cw
        out["accept"][sl] = accept
        out["strong"][sl] = (
            accept & (cp >= 0.92) & (op >= 0.86) & (nclose >= 4) & (nouter >= 6)
        )
        first = take * (has_first[near])
        second = take * (has_second[near])
        out["first"][sl] = (first.sum(1) >= 1.20) & (
            (agree & has_first[near] & close).sum(1) >= 2
        )
        out["second"][sl] = (second.sum(1) >= 1.20) & (
            (agree & has_second[near] & close).sum(1) >= 2
        )
        usable = (object_ratio[near] >= 0.72) & (owner_values[object_code[near]] > 0)
        evidence = take * usable * object_ratio[near]
        owid, confidence = palette_vote(object_code[near], evidence, len(owner_values))
        out["owner"][sl] = owid
        out["owner_ok"][sl] = (
            accept
            & (confidence >= 0.88)
            & (evidence.sum(1) >= 0.60 * total)
            & (
                (agree & usable & (object_code[near] == owid[:, None]) & close).sum(1)
                >= 3
            )
        )

    def field(name):
        return out[name][inverse]

    proposed = field("word")
    target_owner = field("owner")
    measured = field("accept") & (np.abs(rgb - support_rgb[inverse]).mean(1) <= 48)
    strong = field("strong") & (np.abs(rgb - support_rgb[inverse]).mean(1) <= 34)
    weak = weak_codes[sem]
    cross = np.where(np.arange(len(sem)) < split, field("second"), field("first"))
    owner_agrees = (
        (owners > 0)
        & (target_owner == oid)
        & field("owner_ok")
        & (owner_word[oid] == proposed)
        & (owner_counts[oid] >= 0.70 * owner_size[oid])
    )
    mixed = (labels[inverse] == proposed) & (purity[inverse] >= 0.66)
    editable = ~free[sem] & ~fragile[sem]
    if "grounded_name_id" in vertices.dtype.names:
        editable &= (vertices["grounded_name_id"] <= 0) | weak
    raw = measured & (proposed != sem)
    fill = raw & weak
    local = raw & ~weak & editable & strong & (mixed | owner_agrees | cross)

    # Protect specific words and limit how much of any original object can change in one pass.
    def bounded(mask):
        selected = mask.copy()
        cnt = np.bincount(oid[selected & (owners > 0)], minlength=len(owner_values))
        excessive = (owners > 0) & (cnt[oid] > 0.12 * owner_size[oid])
        selected &= ~excessive | weak
        old_counts = np.bincount(sem, minlength=len(words))
        displaced = np.bincount(sem[selected], minlength=len(words))
        selected &= displaced[sem] < old_counts[sem]
        return selected

    change = bounded(fill | local)
    final_sem = np.where(change, proposed, sem)
    assign = (
        measured
        & field("owner_ok")
        & (owners <= 0)
        & (proposed == final_sem)
        & ~structural[proposed]
        & ~weak_codes[proposed]
        & (owner_values[target_owner] > 0)
    )
    rows = np.flatnonzero(change | assign).astype("i4")
    final_ids = np.where(assign[rows], owner_values[target_owner[rows]], owners[rows])
    return rows, words[final_sem[rows]], final_ids
