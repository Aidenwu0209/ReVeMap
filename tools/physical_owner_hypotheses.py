"""Physical ID refinement from measured surfaces and aligned open and native masks.

Only positive owners of the same free-form term can participate. A separate
object vote vetoes merging even through an intermediate fragment. The source
geometry, open labels, and IDs for every other term are left untouched.
"""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from consensus_instance_review import PROTECTED
from scipy.spatial import cKDTree

POLICIES = ("strict", "balanced", "broad", "masks", "surface")


def _pair(i, j):
    return (i, j) if i < j else (j, i)


def observe(labels, records, contacts):
    """Compare objects only within one sensor frame. Count each pose group once.

    Labels give one (term, ID) per 1-based object code. Record columns are
    group, frame, source (0 visible, 1 native, 2 open), object, mask, rays.
    Contact rows give group, frame, first object, second object, smooth rays,
    discontinuous rays. Multiple overlapping open masks are permitted.
    """
    size = {}
    frames = defaultdict(lambda: defaultdict(set))
    for group, frame, src, obj, mask, count in records.tolist():
        if not 1 <= obj <= len(labels):
            raise ValueError("Unknown visible object")
        if not src:
            size[group, frame, obj] = count
        elif count >= 6 and count >= 0.65 * size[group, frame, obj]:
            frames[group, frame, src, int(labels[obj - 1, 0])][obj].add(mask)
    ledger = defaultdict(lambda: defaultdict(set))
    for (g, f, src, _), ids in frames.items():
        for a, b in combinations(sorted(ids), 2):
            ledger[a, b][src if ids[a] & ids[b] else -src].add(g)
    border = defaultdict(lambda: [0, 0])
    for g, f, a, b, near, far in contacts.tolist():
        row = border[_pair(a, b), g, f]
        row[0] += near
        row[1] += far
    for (key, g, _), (near, far) in border.items():
        if near >= 4 and near >= 3 * far:
            ledger[key][3].add(g)
        if far >= 4 and far >= near:
            ledger[key][-3].add(g)
    return ledger


def candidates(
    vertices,
    classes,
    labels,
    records,
    contacts,
    separate=(),
    *,
    measured_count=None,
    protect_devices=True,
):
    """Measure candidate affinities once for all policies, without annotations."""
    n = len(vertices) if measured_count is None else measured_count
    if not 0 < n <= len(vertices):
        raise ValueError("Expected a nonempty measured prefix")
    v = vertices[:n]
    words = v["semantic_id"]
    ids = v["instance_id"]
    xyz = np.column_stack([v[k] for k in "xyz"]).astype("f4")
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")]).astype("f4")
    native = v["native_source_instance_id"]
    protected = set(ids[v["grounded_name_id"] > 0])
    if protect_devices:
        devices = [
            int(k)
            for k, name in classes.items()
            if name.lower().strip() in PROTECTED | {"display"}
        ]
        protected.update(ids[np.isin(words, devices)])
    totals = Counter(ids[ids > 0].tolist())
    grants = observe(labels, records, contacts)
    apart = {_pair(int(i), int(j)) for i, j, c in separate if c > 0}
    for (a, b), ev in grants.items():
        if ev[-1] or ev[-2] or len(ev[-3]) >= 2:
            apart.add(_pair(int(labels[a - 1, 1]), int(labels[b - 1, 1])))
    segments = defaultdict(list)
    blobs = {}
    for code, (term, oid) in enumerate(labels.tolist(), 1):
        if oid <= 0 or oid in protected:
            continue
        ix = np.flatnonzero((words == term) & (ids == oid))
        if not len(ix):
            raise ValueError("Capture and vertex ownership disagree")
        if len(ix) < 10:
            continue
        lo, hi = np.quantile(xyz[ix], [0.01, 0.99], axis=0)
        segments[term].append((len(ix), oid, code))
        blobs[code] = (ix, lo, hi)
    result = []
    trees = {}
    for word, group in segments.items():
        for (small, i, a), (large, j, b) in combinations(sorted(group), 2):
            if _pair(i, j) in apart or large < 50 or large < 0.68 * totals[j]:
                continue
            source, l1, h1 = blobs[a]
            target, l2, h2 = blobs[b]
            if np.max(np.maximum(l1 - h2, l2 - h1)) > 0.14:
                continue
            if b not in trees:
                trees[b] = cKDTree(xyz[target])
            sample = source[:: max(1, (small + 1499) // 1500)]
            d, k = trees[b].query(xyz[sample], workers=1)
            q10, med = np.quantile(d, [0.1, 0.5])
            if q10 > 0.125 or med > 0.55:
                continue
            close = d < 0.1
            inside = np.all(
                (xyz[sample] >= l2 - 0.08) & (xyz[sample] <= h2 + 0.08), axis=1
            )
            color = (
                float(
                    np.median(
                        np.abs(rgb[sample[close]] - rgb[target[k[close]]]).mean(1)
                    )
                )
                if close.any()
                else 255.0
            )
            idx, counts = np.unique(
                native[target][native[target] > 0], return_counts=True
            )
            same = np.isin(native[sample], idx[counts >= max(6, 0.04 * counts.sum())])
            ev = grants[_pair(a, b)]
            smooth = ev[3] - ev[-3]
            shared = ev[1] | ev[2]
            evidence = shared | smooth
            ratio = small / large
            score = (
                1.5 * min(4, len(shared))
                + min(4, len(smooth)) * 0.65
                + 2.5 * close.mean()
                + 1.3 * inside.mean()
                + 2 * same.mean()
                - med * 4
                - color * 0.012
                - ratio
            )
            result.append(
                {
                    "word": word,
                    "source": i,
                    "target": j,
                    "small": small,
                    "large": large,
                    "purity": small / totals[i],
                    "median": float(med),
                    "d10": float(q10),
                    "color": color,
                    "inside": float(inside.mean()),
                    "near": float(close.mean()),
                    "ancestry": float(same.mean()),
                    "shared": len(shared),
                    "native": len(ev[1]),
                    "free": len(ev[2]),
                    "smooth": len(smooth),
                    "gap": len(ev[-3]),
                    "groups": len(evidence),
                    "score": float(score),
                }
            )
    return result, apart


def eligible(r, mode):
    if mode not in POLICIES:
        raise ValueError(mode)
    co = r["shared"]
    smooth = r["smooth"]
    near = r["near"]
    inside = r["inside"]
    ratio = r["small"] / r["large"]
    color = r["color"]
    if r["gap"] or color > 55 or r["d10"] > 0.10:
        return False
    # Moving the wrong term off a mixed owner splits the two objects. Require
    # independent spatial and visual support for this more invasive change.
    if r["purity"] < 0.68 and not (r["groups"] >= 2 and near > 0.6 and inside > 0.7):
        return False
    tight = near >= 0.75 and inside >= 0.78 and ratio < 0.38 and color <= 36
    contact = (
        smooth >= 2 and near >= 0.32 and inside >= 0.50 and ratio < 0.65 and color <= 40
    )
    duplicate = r["ancestry"] > 0.58 and near > 0.23 and inside > 0.45 and color <= 42
    camera = (
        co >= 2
        and r["median"] <= 0.32
        and (near > 0.27 or inside > 0.6 or r["ancestry"] > 0.4)
    )
    if mode == "strict":
        return tight and (co >= 1 or smooth >= 2)
    if mode == "masks":
        return camera or (co > 0 and (tight or contact or duplicate))
    if mode == "surface":
        return contact or (tight and (smooth or duplicate))
    standard = (
        camera
        or contact
        or (tight and (co or smooth or duplicate))
        or (duplicate and (co or smooth))
    )
    if mode == "balanced":
        return bool(standard)
    return (
        standard
        or tight
        or duplicate
        or (
            co + smooth >= 1
            and ratio < 0.5
            and inside > 0.4
            and near > 0.35
            and color <= 45
        )
    )


def resolve(hypotheses, apart, mode="balanced"):
    """Keep the original ID on ambiguous votes or conflicting transitive links."""
    by_source = defaultdict(list)
    for row in hypotheses:
        if eligible(row, mode):
            by_source[row["source"]].append(row)
    best = []
    for rows in by_source.values():
        rows.sort(key=lambda r: (-r["score"], r["target"]))
        if len(rows) > 1 and rows[0]["score"] - rows[1]["score"] < 0.65:
            continue
        best.append(rows[0])
    accepted = []
    members = defaultdict(set)
    retired = set()
    for row in sorted(best, key=lambda r: (-r["score"], r["source"])):
        i, j = row["source"], row["target"]
        if i in retired or j in retired or i in members or _pair(i, j) in apart:
            continue
        if any(_pair(i, k) in apart for k in members[j]):
            continue
        accepted.append(row)
        retired.add(i)
        members[j].add(i)
    return accepted


def associate(
    vertices,
    classes,
    labels,
    records,
    contacts,
    separate=(),
    *,
    mode="balanced",
    measured_count=None,
    protect_devices=True,
):
    evidence, apart = candidates(
        vertices,
        classes,
        labels,
        records,
        contacts,
        separate,
        measured_count=measured_count,
        protect_devices=protect_devices,
    )
    accepted = resolve(evidence, apart, mode)
    new = vertices["instance_id"].copy()
    for row in accepted:
        sel = (vertices["instance_id"] == row["source"]) & (
            vertices["semantic_id"] == row["word"]
        )
        new[sel] = row["target"]
    return new, accepted
