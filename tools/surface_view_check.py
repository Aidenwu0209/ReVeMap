"""Verify geometry proposals by tracing short paths across independent measured RGB-D images."""

import numpy as np
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from surface_graph import ROOM, UNNAMED
from view_consensus import visible


def select_positions(poses, exclude, limit=40):
    frames = sorted(set(poses) - set(exclude))
    if len(frames) > 180:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 180, dtype=int)]
    chosen = []
    centers = []
    for f in frames:
        p = np.asarray(poses[f])[:3, 3]
        if centers and np.linalg.norm(np.asarray(centers) - p, axis=1).min() < 0.12:
            continue
        chosen.append(f)
        centers.append(p)
    if len(chosen) > limit:
        chosen = [chosen[i] for i in np.linspace(0, len(chosen) - 1, limit, dtype=int)]
    return chosen


def landmark_rows(
    xyz, rgb, word, owners, query, want, want_id, blocked, weak, structural
):
    """Find distinct nearby measured anchors of the candidate term and a competing term."""
    eligible = np.flatnonzero(~blocked & ~np.isin(word, weak))
    missing = np.full((len(query), 6), -1, "i4")
    if not len(eligible) or not len(query):
        return missing, missing.copy()
    coords = xyz[eligible]
    cells = np.floor((coords - coords.min(0)) / 0.018).astype("i8")
    dims = cells.max(0) + 1
    keys = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    _, sel = np.unique(keys, return_index=True)
    anchors = eligible[sel]
    tree = cKDTree(xyz[anchors])
    winners = missing.copy()
    rivals = missing.copy()
    k = np.arange(1, min(len(anchors), 72) + 1)
    for lo in range(0, len(query), 2048):
        sl = slice(lo, lo + 2048)
        j = query[sl]
        dist, near = tree.query(xyz[j], k=k)
        near = anchors[near]
        color = np.abs(rgb[near].astype("i2") - rgb[j, None].astype("i2")).mean(2)
        ok = (dist > 0.012) & (dist < 0.175) & (color < 64)
        target = word[near] == want[sl, None]
        targeted_id = (want_id[sl] > 0) & ~np.isin(want[sl], structural)
        same_id = owners[near] == want_id[sl, None]
        good = target & (~targeted_id[:, None] | same_id)
        other = (~target) | (targeted_id[:, None] & (owners[near] > 0) & ~same_id)
        cost = dist + 0.0009 * color
        for group, buf in ((good, winners), (other, rivals)):
            score = np.where(ok & group, cost, np.inf)
            order = np.argsort(score, axis=1)[:, :6]
            best = np.take_along_axis(near, order, axis=1)
            valid = np.isfinite(np.take_along_axis(score, order, axis=1))
            buf[sl, : best.shape[1]] = np.where(valid, best, -1)
    return winners, rivals


def path_quality(qpix, apix, depth, rgb):
    """Compare a visible point and its anchor using raw samples inside the connecting pixel segment."""
    w = depth.shape[1]
    qy, qx = np.divmod(qpix, w)
    ay, ax = np.divmod(apix, w)
    length = np.hypot(qx - ax, qy - ay)
    src = depth[qy, qx] * 0.001
    dst = depth[ay, ax] * 0.001
    ok = (
        (length >= 1.5)
        & (length <= 42)
        & (src > 0.2)
        & (dst > 0.2)
        & (np.abs(src - dst) < 0.18)
    )
    result = np.full(len(qpix), np.inf, "f4")
    hit = np.flatnonzero(ok)
    if not len(hit):
        return result
    tt = np.linspace(0, 1, 9, dtype="f4")[None, :]
    xx = np.rint(qx[hit, None] * (1 - tt) + ax[hit, None] * tt).astype("i4")
    yy = np.rint(qy[hit, None] * (1 - tt) + ay[hit, None] * tt).astype("i4")
    z = depth[yy, xx].astype("f4") * 0.001
    expected = 1 / ((1 - tt) / src[hit, None] + tt / dst[hit, None])
    err = np.abs(z - expected)
    color = rgb[yy, xx].astype("i2")
    edges = np.abs(np.diff(color, axis=1)).mean(2)
    ends = np.abs(color[:, 0] - color[:, -1]).mean(1)
    good = (
        np.all(z > 0.2, axis=1)
        & (np.max(err, axis=1) < 0.017 + 0.004 * src[hit])
        & (edges.max(1) < 52)
        & (ends < 43)
    )
    merit = (
        0.0007 * src[hit] * length[hit]
        + 0.0005 * ends
        + 0.00045 * edges.max(1)
        + 1.25 * err.max(1)
    )
    result[hit[good]] = merit[good]
    return result


def fresh_votes(
    vertices, registered, branches, sensor_path, excluded, vocabulary, proposal
):
    rows, want, wanted_ids = proposal
    yes = np.zeros(len(rows), "u2")
    no = yes.copy()
    observed = yes.copy()
    note = []
    if not len(rows):
        return yes, no, observed, note
    word = vertices["semantic_id"]
    owners = vertices["instance_id"]
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    weak = [int(k) for k, v in vocabulary.items() if v.strip().casefold() in UNNAMED]
    structural = [int(k) for k, v in vocabulary.items() if v.strip().casefold() in ROOM]
    blocked = np.zeros(len(word), bool)
    blocked[rows] = True
    cam = AlignedSensor(sensor_path)
    try:
        for lo, hi, poses in branches:
            ix = np.flatnonzero((rows >= lo) & (rows < hi))
            qs = rows[ix] - lo
            if not len(ix):
                continue
            win, rival = landmark_rows(
                registered[lo:hi],
                rgb[lo:hi],
                word[lo:hi],
                owners[lo:hi],
                qs,
                want[ix],
                wanted_ids[ix],
                blocked[lo:hi],
                weak,
                structural,
            )
            anchors = np.column_stack((win, rival))
            use = np.unique(np.r_[qs, anchors[anchors >= 0]])
            position = np.searchsorted(use, qs)
            ap = np.searchsorted(use, np.maximum(anchors, 0))
            pos = registered[lo:hi][use]
            col = rgb[lo:hi][use]
            frames = select_positions(poses, excluded)
            note.append(frames)
            for f in frames:
                dep = cam.depth(f)
                photo = cam.color(f)
                vi, px = visible(pos, poses[f], cam, dep, photo.reshape(-1, 3), col, 0)
                pixel = np.full(len(use), -1, "i4")
                pixel[vi] = px
                mid = pixel[position]
                flat = pixel[ap]
                valid = (anchors >= 0) & (mid[:, None] >= 0) & (flat >= 0)
                qq, aa = np.nonzero(valid)
                if not len(qq):
                    continue
                merit = np.full(anchors.shape, np.inf, "f4")
                merit[qq, aa] = path_quality(mid[qq], flat[qq, aa], dep, photo)
                scores = []
                for m in (merit[:, :6], merit[:, 6:]):
                    # Two different measured anchor pixels must support a surface in the same view.
                    first = m.argmin(1)
                    pp = flat[:, :6] if len(scores) == 0 else flat[:, 6:]
                    selected = pp[np.arange(len(m)), first]
                    other = np.where(pp != selected[:, None], m, np.inf)
                    scores.append(np.maximum(m.min(1), other.min(1)))
                a, b = scores
                yes[ix] += np.isfinite(a) & (a + 0.007 < b)
                no[ix] += np.isfinite(b) & (b + 0.007 < a)
                observed[ix] += np.isfinite(a) | np.isfinite(b)
    finally:
        cam.close()
    return yes, no, observed, note


def consistent_updates(vertices, vocabulary, proposal, yes, no):
    rows, new, target = proposal
    original = vertices["semantic_id"]
    owners = vertices["instance_id"]
    stuff = [int(k) for k, n in vocabulary.items() if n.strip().casefold() in ROOM]
    old = original[rows]
    oid = owners[rows]
    # A portable identity cannot acquire a conflicting name solely from its neighbour.
    unique, encoded = np.unique(original, return_inverse=True)
    encoded = encoded.ravel()
    ids, code = np.unique(np.maximum(owners, 0), return_inverse=True)
    code = code.ravel()
    keys = code.astype("i8") * len(unique) + encoded
    present, freq = np.unique(keys, return_counts=True)
    need = np.searchsorted(ids, np.maximum(target, 0)).astype("i8") * len(
        unique
    ) + np.searchsorted(unique, new)
    k = np.searchsorted(present, need)
    kk = np.minimum(k, len(present) - 1)
    amount = np.where((k < len(present)) & (present[kk] == need), freq[kk], 0)
    owner_size = np.bincount(code)[np.searchsorted(ids, np.maximum(target, 0))]
    established = amount >= np.maximum(6, 0.04 * owner_size)
    occupied = (oid > 0) & ~np.isin(new, stuff)
    semantics = (new != old) & (~occupied | established)
    assignment = (oid <= 0) & (target > 0) & established
    sibling = ~semantics & (old != new)
    assignment &= ~sibling
    veto = (no >= 2) & (no >= 2 * yes + 1)
    accepted = ~veto
    change = semantics & accepted
    claim = assignment & accepted
    # Never remove the last instance of an actual source word.
    old_counts = np.bincount(encoded, minlength=len(unique))
    displaced = np.bincount(encoded[rows[change]], minlength=len(unique))
    change &= displaced[encoded[rows]] < old_counts[encoded[rows]]
    claim &= (old == new) | change
    use = change | claim
    return (
        rows[use],
        np.where(change[use], new[use], old[use]),
        np.where(claim[use], target[use], oid[use]),
    )
