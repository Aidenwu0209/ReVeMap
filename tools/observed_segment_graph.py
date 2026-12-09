"""Lift RGB-D mask evidence onto existing object segments using independent camera positions."""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from heavy_rgbd_camera import select_views, view_groups, OPENING, STRUCTURE, WEAK
from heavy_rgbd_anchors import original_words
from heavy_rgbd_policy import preserve_last_occurrence
from view_consensus import visible, norm
from surface_graph import grouped_mode
from render_observed_camera import AlignedSensor


def representatives(v, g, branches):
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")])
    xyz = np.column_stack([v[k] for k in ("x", "y", "z")])
    inv = g["inverse"]
    loss = np.linalg.norm(xyz - g["xyz"][inv], axis=1) + 0.00028 * np.abs(
        rgb - g["rgb"][inv]
    ).mean(1)
    result = []
    for lo, hi, poses in branches:
        cells = inv[lo:hi]
        order = np.lexsort((loss[lo:hi], cells))
        rr = lo + order[np.r_[True, np.diff(cells[order]) != 0]]
        result.append((rr, poses))
    return rgb, result


def observation_votes(
    v,
    classes,
    g,
    pos,
    branches,
    sensor_path,
    detection_root,
    records,
    excluded,
    check,
    limit,
):
    inv = g["inverse"]
    n = len(g["xyz"])
    max_owner = max(1, int(v["instance_id"].max()) + 1)
    words = v["semantic_id"]
    ids = v["instance_id"]
    key = {
        norm(w): int(k) for k, w in classes.items() if norm(w) not in WEAK | STRUCTURE
    }
    props, names = grouped_mode(inv, words, n)
    nonzero = ids > 0
    own, oc = grouped_mode(inv[nonzero], ids[nonzero], n)
    own[oc < 0.60 * np.maximum(1, np.bincount(inv[nonzero], minlength=n))] = 0
    rgb, reps = representatives(v, g, branches)
    poses = {}
    for _, p in reversed(reps):
        poses.update(p)
    frames = select_views(poses, set(poses) & set(records) - set(excluded), limit)
    groups = view_groups(branches, frames)
    ballot_cell = []
    ballot_target = []
    ballot_mass = []
    used = []
    observed = np.zeros(n, "u2")
    with_camera = AlignedSensor(sensor_path)
    try:
        for group in groups:
            value = np.full(n, -1, "i8")
            strength = np.zeros(n, "f4")
            disputed = np.zeros(n, bool)
            seen = np.zeros(n, bool)
            for f in group:
                rec = records[f]
                depth = with_camera.depth(f)
                photo = with_camera.color(f).reshape(-1, 3)
                rows = []
                uv = []
                for rr, stream in reps:
                    if f in stream:
                        j, pix = visible(
                            pos[rr], stream[f], with_camera, depth, photo, rgb[rr], 0
                        )
                        rows.append(rr[j])
                        uv.append(pix)
                if not rows:
                    continue
                at = np.concatenate(rows)
                pixels = np.concatenate(uv)
                cells, ix = np.unique(inv[at], return_index=True)
                pixels = pixels[ix]
                if len(cells) < 10:
                    continue
                y, x = np.divmod(pixels, depth.shape[1])
                with np.load(
                    check(detection_root / rec["file"], rec["sha256"]),
                    allow_pickle=False,
                ) as arr:
                    h, w = map(int, arr["shape"])
                    scores = arr["scores"]
                    terms = arr["terms"]
                    pack = arr["masks"]
                    if (h, w) != with_camera.color_shape or len(scores) != rec["count"]:
                        raise ValueError("Wrong mask registration")
                    if with_camera.aligned:
                        yp, xp = y, x
                    else:
                        yp = np.rint(with_camera.my[y, x]).astype("i4")
                        xp = np.rint(with_camera.mx[y, x]).astype("i4")
                    flat = (yp * w + xp).clip(0, w * h - 1)
                    byte = flat // 8
                    bit = (7 - flat % 8).astype("u1")
                    by_class = defaultdict(list)
                    for r in np.flatnonzero(scores >= 0.72):
                        sem = key.get(norm(terms[r]))
                        if sem is None:
                            continue
                        hit = ((pack[r, byte] >> bit) & 1).astype(bool)
                        if hit.sum() >= 12:
                            by_class[sem].append((hit, float(scores[r]), int(r)))
                seen[cells] = True
                used.append(f)
                for sem, obs in by_class.items():
                    same = (props[cells] == sem) & (own[cells] > 0)
                    if same.sum() < 12:
                        continue
                    for hit, conf, row in obs:
                        counts = np.bincount(
                            own[cells[same & hit]], minlength=max_owner
                        )
                        principal = int(counts.argmax())
                        amount = counts[principal]
                        total = counts.sum()
                        if (
                            amount < 10
                            or amount < 0.69 * total
                            or amount < 0.20 * hit.sum()
                        ):
                            continue
                        affected = cells[hit]
                        code = sem * max_owner + principal
                        quality = conf * (0.7 + 0.3 * amount / max(total, 1))
                        rival = (value[affected] >= 0) & (value[affected] != code)
                        disputed[
                            affected[
                                rival & (np.abs(strength[affected] - quality) < 0.095)
                            ]
                        ] = True
                        take = quality > strength[affected]
                        ii = affected[take]
                        value[ii] = code
                        strength[ii] = quality
            keep = np.flatnonzero((value >= 0) & ~disputed)
            ballot_cell.append(keep)
            ballot_target.append(value[keep])
            ballot_mass.append(strength[keep])
            observed[seen] += 1
    finally:
        with_camera.close()
    winner = np.full(n, -1, "i8")
    votes = np.zeros(n, "i4")
    share = np.zeros(n, "f4")
    if ballot_cell and sum(map(len, ballot_cell)):
        c = np.concatenate(ballot_cell)
        code = np.concatenate(ballot_target)
        weight = np.concatenate(ballot_mass)
        stride = int(code.max()) + 1
        unique, idx, counts = np.unique(
            c.astype("i8") * stride + code, return_inverse=True, return_counts=True
        )
        idx = idx.ravel()
        mass = np.bincount(idx, weights=weight)
        cc, tt = np.divmod(unique, stride)
        order = np.lexsort((tt, -mass, cc))
        chosen = order[np.r_[True, np.diff(cc[order]) != 0]]
        win = cc[chosen]
        winner[win] = tt[chosen]
        votes[win] = counts[chosen]
        share[win] = mass[chosen] / np.bincount(cc, weights=mass, minlength=n)[win]
    return dict(
        cell_word=np.where(winner >= 0, winner // max_owner, -1),
        cell_owner=np.where(winner >= 0, winner % max_owner, 0),
        votes=votes,
        share=share,
        observed=observed,
        frames=sorted(set(used)),
        groups=len(groups),
    )


def apply_votes(v, classes, native, g, ind, ballots):
    old = v["semantic_id"]
    ids = v["instance_id"]
    iv = g["inverse"]
    cw = ballots["cell_word"]
    ci = ballots["cell_owner"]
    words = old.copy()
    out = ids.copy()
    names = np.array(
        [
            classes.get(str(q), "").strip().lower()
            for q in range(max(map(int, classes)) + 1)
        ]
    )
    nonnative = ~np.isin(
        names, [str(x).strip().lower() for x in native.values()] + list(WEAK)
    )
    opened = np.isin(names, list(OPENING | {"blinds"}))
    protected = nonnative[old] | (v["grounded_name_id"] > 0) | opened[old]
    observed = np.maximum(1, ballots["observed"])
    stable = (
        (ballots["votes"] >= 2)
        & (ballots["share"] >= 0.86)
        & (ballots["votes"] / observed >= 0.48)
        & (cw >= 0)
        & (ci > 0)
    )
    choices = np.flatnonzero(
        stable[iv] & ((ids == 0) | (ids == ci[iv])) & ~opened[np.maximum(0, cw[iv])]
    )
    native_term = original_words(v, classes, native)
    for oid in np.unique(ci[iv[choices]]):
        involved = choices[ci[iv[choices]] == oid]
        for target in np.unique(cw[iv[involved]]):
            q = involved[cw[iv[involved]] == target]
            cells = iv[q]
            anchors = np.unique(iv[(ids == oid) & (old == target)])
            if len(anchors) < 8:
                continue
            ds, at = cKDTree(g["xyz"][anchors]).query(g["xyz"][cells], k=1)
            color = np.linalg.norm(g["rgb"][cells] - g["rgb"][anchors[at]], axis=1)
            rgb = (
                (g["votes"][cells] > 0)
                & (g["term"][cells] == target)
                & (g["share"][cells] >= 0.69)
            ) | (
                (ind["votes"][cells] > 0)
                & (ind["term"][cells] == target)
                & (ind["share"][cells] >= 0.69)
            )
            origin = native_term[q] == target
            confirmed = (
                (ds <= 0.105)
                & (color < 73)
                & (
                    rgb
                    | origin
                    | (
                        (ballots["votes"][cells] >= 3)
                        & (ds <= 0.060)
                        & (ballots["share"][cells] >= 0.94)
                    )
                )
            )
            # A literal open word can extend from a witnessed object without erasing a different grounded name.
            sem = confirmed & ~protected[q]
            words[q[sem]] = target
            fill = (
                (ids[q] <= 0) & ((old[q] == target) | sem) & (ds <= 0.14) & (color < 82)
            )
            out[q[fill]] = oid
    kept = preserve_last_occurrence(old, words.copy(), len(names))
    restore = kept != words
    out[restore] = ids[restore]
    return kept, out
