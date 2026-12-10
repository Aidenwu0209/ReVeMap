"""Regroup existing physical IDs using native masks and measured camera evidence."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SUPPORTED = {
    "chair",
    "table",
    "desk",
    "sofa",
    "bed",
    "cabinet",
    "sink",
    "toilet",
    "picture",
    "refrigerator",
    "bathtub",
    "counter",
}


def sample(indices, limit):
    step = max(1, (len(indices) + limit - 1) // limit)
    return indices[::step]


def owner_stats(owners, words):
    ids = np.maximum(owners, 0)
    total = np.bincount(ids)
    pairs, counts = np.unique(np.column_stack((ids, words)), axis=0, return_counts=True)
    order = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
    winners = order[np.r_[True, np.diff(pairs[order, 0]) != 0]]
    mode = np.zeros(len(total), dtype=words.dtype)
    purity = np.zeros(len(total), dtype=float)
    idx = pairs[winners, 0]
    mode[idx] = pairs[winners, 1]
    purity[idx] = counts[winners] / total[idx]
    return mode, total, purity


def visible_words(observations, cells, minimum, *, inclusive=True):
    share = observations["share"]
    keep = share >= minimum if inclusive else share > minimum
    idx = observations["cell"][keep]
    words = np.full(cells, -1, dtype="i8")
    owners = np.full(cells, -1, dtype="i8")
    votes = np.zeros(cells, dtype="i8")
    words[idx] = observations["word"][keep]
    owners[idx] = observations["owner"][keep]
    votes[idx] = observations["votes"][keep]
    return words, owners, votes


def components(xyz, indices):
    keys = np.floor(xyz[indices] / 0.055).astype("i8")
    blocks, inv = np.unique(keys, axis=0, return_inverse=True)
    pairs = cKDTree(blocks).query_pairs(1.76, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), "u1"), (pairs[:, 0], pairs[:, 1])),
        shape=(len(blocks), len(blocks)),
    )
    _, labels = connected_components(graph.tocsr(), directed=False)
    group = labels[inv.ravel()]
    order = np.argsort(group)
    for part in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        yield indices[part]


def native_anchors(native, owners, anchors):
    pairs, counts = np.unique(
        np.column_stack((native[anchors], owners[anchors])), axis=0, return_counts=True
    )
    votes = np.bincount(pairs[:, 0], weights=counts, minlength=int(native.max()) + 1)
    order = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
    best = order[np.r_[True, np.diff(pairs[order, 0]) != 0]]
    chosen = np.zeros(len(votes), "i8")
    fraction = np.zeros(len(votes))
    src = pairs[best, 0]
    chosen[src] = pairs[best, 1]
    fraction[src] = counts[best] / votes[src]
    chosen[0] = 0
    masks = {}
    for (src, owner), count in zip(pairs, counts):
        if src > 0:
            masks.setdefault(owner, {})[src] = int(count)
    return votes, chosen, fraction, masks


def native_surface(
    xyz,
    owners,
    words,
    allowed,
    native,
    native_confirmed,
    inverse,
    fresh,
    measured,
    same,
    separate,
):
    out = owners.copy()
    mode, total, purity = owner_stats(owners, words)
    ncell = len(fresh["term"])
    mword, mowner, mcount = visible_words(measured, ncell, 0.72)
    observed = np.where(
        (fresh["votes"] >= 1) & (fresh["share"] >= 0.68) & (fresh["prob"] >= 0.5),
        fresh["term"],
        -1,
    )
    evidence = (mword[inverse] == words) | (observed[inverse] == words)
    for word in np.unique(words[allowed]):
        indices = np.flatnonzero(allowed & (words == word))
        anchors = np.flatnonzero(
            (owners > 0) & (words == word) & (mode[np.maximum(owners, 0)] == word)
        )
        if not len(anchors):
            continue
        votes, best, fraction, masks = native_anchors(native, owners, anchors)
        targets = indices[
            (owners[indices] <= 0) | (mode[np.maximum(owners[indices], 0)] != word)
        ]
        if len(targets):
            distance, near = cKDTree(xyz[anchors]).query(xyz[targets], workers=1)
            candidate = owners[anchors[near]]
            cell = inverse[targets]
            src = native[targets]
            same_mask = (mword[cell] == word) & (mowner[cell] == candidate)
            veto = (
                (observed[cell] >= 0)
                & (observed[cell] != word)
                & (fresh["votes"][cell] >= 2)
            ) | (
                (mword[cell] == word)
                & (mowner[cell] > 0)
                & (mowner[cell] != candidate)
                & (mcount[cell] >= 2)
            )
            source_support = (
                (best[src] == candidate)
                & (votes[src] >= 11)
                & (fraction[src] >= 0.68)
                & (distance <= 0.25)
            )
            local_support = (distance <= 0.095) & (
                same_mask | ((observed[cell] == word) & native_confirmed[targets])
            )
            take = (source_support | local_support) & ~veto
            out[targets[take]] = candidate[take]

        ordered = sorted(np.unique(owners[anchors]), key=lambda owner: total[owner])
        blocks = {o: sample(anchors[owners[anchors] == o], 2500) for o in ordered}
        bounds = {o: (xyz[j].min(0), xyz[j].max(0)) for o, j in blocks.items()}
        retired, receivers = set(), set()
        for small in ordered:
            if purity[small] < 0.70:
                continue
            lower, upper = bounds[small]
            hist = masks.get(small, {})
            top = max(hist, key=hist.get, default=None)
            candidates = []
            for large in ordered:
                pair = tuple(sorted((small, large)))
                if (
                    (total[small], small) >= (total[large], large)
                    or purity[large] < 0.70
                    or pair in separate
                ):
                    continue
                lo, hi = bounds[large]
                if (
                    np.linalg.norm(np.maximum(0, np.maximum(lower - hi, lo - upper)))
                    > 0.15
                ):
                    continue
                dest = masks.get(large, {})
                native_agrees = (
                    top is not None
                    and hist[top] >= max(16, 0.53 * sum(hist.values()))
                    and dest.get(top, 0) >= max(16, 0.22 * sum(dest.values()))
                )
                hits = same.get(pair, 0)
                if hits < 1 and not native_agrees:
                    continue
                distance = cKDTree(xyz[blocks[large]]).query(
                    xyz[blocks[small]], workers=1
                )[0]
                median = np.median(distance)
                q20 = np.quantile(distance, 0.2)
                if not (
                    (hits >= 2 and median < 0.26 and q20 < 0.09)
                    or (native_agrees and median < 0.17 and q20 < 0.055)
                ):
                    continue
                original = owners == small
                if allowed[original].all() and (
                    native_agrees or evidence[original].any()
                ):
                    candidates.append(
                        (2 * min(hits, 5) + 3 * native_agrees - 3 * median, large)
                    )
            if small in retired or small in receivers:
                continue
            for _, large in sorted(candidates, reverse=True):
                if large not in retired:
                    out[out == small] = large
                    retired.add(small)
                    receivers.add(large)
                    break
    return out


def connect_surfaces(xyz, owners, words, inverse, fresh, measured, parts):
    mode, _, _ = owner_stats(owners, words)
    mword, mowner, _ = visible_words(measured, len(fresh["term"]), 0.68)
    observed = np.where(
        (fresh["votes"] > 0) & (fresh["share"] > 0.64) & (fresh["prob"] > 0.48),
        fresh["term"],
        -1,
    )
    out = owners.copy()
    for word, indices in parts:
        cells = np.unique(inverse[indices])
        if len(indices) < 20 or len(cells) < 8:
            continue
        mask_support = mword[cells] == word
        rgb_support = observed[cells] == word
        if not (mask_support.any() or rgb_support.any()):
            continue
        local = owners[indices]
        anchored = (local > 0) & (mode[np.maximum(0, local)] == word)
        labels, sizes = np.unique(local[anchored], return_counts=True)
        keep = sizes >= max(9, min(65, 0.025 * len(indices)))
        if not keep.any():
            continue
        anchors = indices[np.isin(local, labels[keep])]
        target = indices[~anchored]
        if not len(target):
            continue
        distance, near = cKDTree(xyz[anchors]).query(xyz[target], workers=1)
        proposal = owners[anchors[near]]
        cell = inverse[target]
        veto = (
            (mword[cell] == word) & (mowner[cell] > 0) & (mowner[cell] != proposal)
        ) | (
            (observed[cell] >= 0)
            & (observed[cell] != word)
            & (fresh["votes"][cell] >= 2)
        )
        size_support = keep.sum() == 1 and sizes[keep][0] >= 0.2 * len(indices)
        radius = (
            0.40
            if size_support and max(mask_support.sum(), rgb_support.sum()) >= 3
            else 0.20
        )
        take = (distance < radius) & ~veto
        out[target[take]] = proposal[take]
    return out


def fragment_score(
    xyz, native, cells, mword, mowner, word, who, other, source, dest, hits
):
    if len(source) > 0.85 * len(dest):
        return None
    at = sample(source, 3500)
    distance = cKDTree(xyz[sample(dest, 5500)]).query(xyz[at], workers=1)[0]
    close = np.mean(distance < 0.075)
    median = np.median(distance)
    if close < 0.10 or median > 0.32:
        return None
    first, second = native[source], native[dest]
    first, second = first[first > 0], second[second > 0]
    common = 0.0
    if len(first) and len(second):
        ids, count = np.unique(second, return_counts=True)
        common = np.isin(first, ids[count >= max(8, 0.065 * len(second))]).mean()
    group, mask = mowner[cells[source]], mword[cells[source]] == word
    own, other_votes = (mask & (group == who)).sum(), (mask & (group == other)).sum()
    lower, upper = np.quantile(xyz[dest], [0.01, 0.99], axis=0)
    overlap = (
        (xyz[at] >= lower - 0.07).all(1) & (xyz[at] <= upper + 0.07).all(1)
    ).mean()
    witnesses = hits >= 2 or (common >= 0.7 and len(first) >= 14)
    supported = (
        (
            witnesses
            and median < 0.24
            and close > 0.23
            and own <= max(8, 0.8 * other_votes)
        )
        or (hits >= 1 and overlap > 0.53 and other_votes > own)
        or (common >= 0.37 and close > 0.31 and overlap > 0.63)
        or (close > 0.64 and overlap > 0.83 and other_votes >= 5 and other_votes > own)
    )
    if supported:
        return common + close + overlap + 0.3 * min(3, hits)
    return None


def merge_fragments(
    xyz, owners, words, native, inverse, fresh, measured, same, separate, parts
):
    mode, _, _ = owner_stats(owners, words)
    mword, mowner, _ = visible_words(
        measured, len(fresh["term"]), 0.70, inclusive=False
    )
    observed = np.where(
        (fresh["votes"] > 0) & (fresh["share"] >= 0.64), fresh["term"], -1
    )
    out = owners.copy()
    for word, indices in parts:
        cells = np.unique(inverse[indices])
        if len(cells) < 18:
            continue
        yes = (observed[cells] == word) | (mword[cells] == word)
        if yes.sum() < 3:
            continue
        local = owners[indices]
        ids, sizes = np.unique(local[local > 0], return_counts=True)
        keep = (mode[ids] == word) & (sizes >= 12)
        physical, sizes = ids[keep], sizes[keep]
        if not len(physical):
            continue
        order = np.argsort(-sizes)
        physical = physical[order]
        merged = set()
        for k, who in enumerate(physical):
            source = indices[local == who]
            winner, score = None, -np.inf
            for other in physical[:k]:
                pair = tuple(sorted((who, other)))
                if pair in separate:
                    continue
                dest = indices[local == other]
                value = fragment_score(
                    xyz,
                    native,
                    inverse,
                    mword,
                    mowner,
                    word,
                    who,
                    other,
                    source,
                    dest,
                    same.get(pair, 0),
                )
                if value is not None and value > score:
                    winner, score = other, value
            if winner is not None and winner not in merged:
                out[source] = winner
                merged.add(who)
        if (
            len(physical) == 1
            and sizes[order[0]] >= 0.20 * len(indices)
            and yes.mean() >= 0.08
        ):
            target = indices[
                (local == 0) | ((local > 0) & (mode[np.maximum(0, local)] != word))
            ]
            if not len(target):
                continue
            who = physical[0]
            distance = cKDTree(xyz[indices[local == who]]).query(
                xyz[target], workers=1
            )[0]
            c = inverse[target]
            veto = (mword[c] == word) & (mowner[c] > 0) & (mowner[c] != who)
            out[target[(distance < 0.65) & ~veto]] = who
    return out


def refine(vertices, classes, inverse, fresh, measured, relations):
    words = vertices["semantic_id"]
    original = vertices["instance_id"]
    if not len(original):
        return original.copy(), {
            "native_surface_edits": 0,
            "connected_surface_edits": 0,
            "fragment_edits": 0,
            "changed_vertices": 0,
        }
    xyz = np.column_stack([vertices[k] for k in "xyz"]).astype("f4")
    allowed = np.isin(
        words, [int(k) for k, v in classes.items() if v.casefold() in SUPPORTED]
    )
    allowed &= vertices["grounded_name_id"] == 0
    # Use dense ranks internally so large sparse incoming IDs cannot allocate a giant matrix.
    values = np.unique(
        np.r_[0, original[original > 0], measured["owner"][measured["owner"] > 0]]
    )

    def remap(a):
        return np.where(a > 0, np.searchsorted(values, np.maximum(a, 0)), a).astype(
            "i8"
        )

    owners = remap(original)
    measured = dict(measured, owner=remap(measured["owner"]))
    known = {int(o): i for i, o in enumerate(values) if o > 0}

    def build(rows):
        return {
            tuple(sorted((known[a], known[b]))): n
            for a, b, n in rows
            if a in known and b in known and n
        }

    same = build(relations["same"])
    separate = set(build(relations["separate"]))
    raw_native = vertices["native_source_instance_id"]
    native_names = np.unique(np.r_[0, raw_native[raw_native > 0]])
    native = np.searchsorted(native_names, np.maximum(raw_native, 0))
    confirmed = (raw_native > 0) & (raw_native == vertices["native_object_id"])
    parts = []
    for word in np.unique(words[allowed]):
        j = np.flatnonzero(allowed & (words == word))
        if len(j) >= 20:
            parts.extend((word, idx) for idx in components(xyz, j))
    anchors = native_surface(
        xyz,
        owners,
        words,
        allowed,
        native,
        confirmed,
        inverse,
        fresh,
        measured,
        same,
        separate,
    )
    surfaces = connect_surfaces(xyz, anchors, words, inverse, fresh, measured, parts)
    final = merge_fragments(
        xyz, surfaces, words, native, inverse, fresh, measured, same, separate, parts
    )
    result = original.copy()
    positive = final > 0
    result[positive] = values[final[positive]]
    if np.any((result != original) & ~allowed):
        raise RuntimeError("A protected vertex was reassigned")
    return result, {
        "native_surface_edits": int((owners != anchors).sum()),
        "connected_surface_edits": int((anchors != surfaces).sum()),
        "fragment_edits": int((surfaces != final).sum()),
        "changed_vertices": int((result != original).sum()),
    }
