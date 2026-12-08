"""Accumulate competing label evidence before making separate semantic and identity decisions."""

from collections import Counter, defaultdict

import cv2
import numpy as np
from accuracy_surface_evidence import pose_cells, reciprocal_proposals, surface_evidence
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from split_observed_instances import matching_masks
from view_consensus import UNNAMED, digest, norm, visible


def dense_label_proposals(
    v, xyz, obs, br, classes, native, sensor, mdir, nr, op, exclude, prior
):
    names = {norm(w): int(i) for i, w in classes.items()}
    native_names = {norm(w) for w in native.values()}
    codes = sorted(map(int, classes))
    codes = np.asarray(codes, "i4")
    convert = np.full(int(codes.max()) + 1, -1, "i2")
    convert[codes] = np.arange(len(codes))
    lut = np.full(max(map(int, native)) + 1, -1, "i4")
    for k, w in native.items():
        if norm(w) not in UNNAMED:
            lut[int(k)] = names.get(norm(w), -1)
    protected = [
        int(k) for k, w in classes.items() if norm(w) not in native_names | UNNAMED
    ]
    weak = [int(k) for k, w in classes.items() if norm(w) in UNNAMED]
    openings = [
        int(k)
        for k, w in classes.items()
        if norm(w) in {"door", "window", "curtain", "showercurtain", "shower curtain"}
    ]
    stuff = [
        int(k) for k, w in classes.items() if norm(w) in {"wall", "floor", "ceiling"}
    ]
    sem = v["semantic_id"]
    ids = v["instance_id"]
    colors = np.column_stack([v[k] for k in ("red", "green", "blue")])
    n = len(v)
    native_index = {int(x["frame_id"]): x for x in nr}
    frames = sorted((set(native_index) | set(op)) - set(exclude))
    if len(frames) > 160:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 160, dtype=int)]
    cells = pose_cells(br, frames)
    votes = np.zeros((n, len(codes)), "u1")
    seen = np.zeros(n, "u1")
    # Surface names from an independently queried pair can compete with the native per-pixel term.
    cam = AlignedSensor(sensor)
    try:
        for bi, (lo, hi, poses) in enumerate(br):
            if hi == lo:
                continue
            groups = defaultdict(list)
            for f, cell in cells[bi].items():
                groups[cell].append(f)
            best = np.full(hi - lo, -1, "i2")
            conflict = np.zeros(hi - lo, bool)
            for group in groups.values():
                touches = []
                for f in group:
                    dep = cam.depth(f)
                    photo = cam.color(f).reshape(-1, 3)
                    j, px = visible(obs[lo:hi], poses[f], cam, dep, photo, colors, lo)
                    if not len(j):
                        continue
                    word = np.full(len(j), -1, "i4")
                    if f in native_index:
                        fp = mdir / "frames" / f"{f:06d}.npz"
                        if digest(fp) != native_index[f]["mask_sha256"]:
                            raise ValueError("Unverified native mask")
                        with np.load(fp) as z:
                            ss, score = cam.align_mask(z["semantic"], z["confidence"])
                        sf = ss.astype("f4")
                        ker = np.ones((3, 3), "u1")
                        inside = (
                            (cv2.erode(sf, ker) == cv2.dilate(sf, ker))
                            & (score >= 0.74)
                        ).ravel()[px]
                        word[inside] = lut[ss.ravel()[px[inside]].astype("i4")]
                    for path, rec in op.get(f, []):
                        for terms, _, mask in matching_masks(path, rec, cam):
                            words = [
                                names[norm(t)]
                                for t in terms
                                if norm(t) in names and norm(t) not in UNNAMED
                            ]
                            if not words:
                                continue
                            mask = (
                                cv2.erode(
                                    mask.astype("u1"), np.ones((3, 3), "u1")
                                ).ravel()[px]
                                > 0
                            )
                            # Corroborated open names remain candidates; a disagreement with a specific native name abstains.
                            if len(set(words)) == 1:
                                ww = words[0]
                            else:
                                continue
                            ix = np.flatnonzero(mask)
                            agrees = np.isin(word[ix], words)
                            missing = word[ix] == -1
                            word[ix[missing]] = ww
                            clash = ~agrees & ~missing
                            word[ix[clash]] = -2
                    valid = word >= 0
                    j0 = j[valid] - lo
                    w = convert[word[valid]]
                    conflict[j0] |= (best[j0] >= 0) & (best[j0] != w)
                    best[j0] = w
                    touches.append(j0)
                if touches:
                    touched = np.unique(np.concatenate(touches))
                    ok = touched[(~conflict[touched]) & (best[touched] >= 0)]
                    votes[ok + lo, best[ok]] += 1
                    seen[touched + lo] += 1
                    best[touched] = -1
                    conflict[touched] = False
    finally:
        cam.close()
    rows = np.arange(n)
    winner_col = np.argmax(votes, axis=1)
    winner = codes[winner_col]
    best = votes[rows, winner_col].astype("i2")
    old = votes[rows, convert[sem]].astype("i2")
    prev_j, prev_sem, prev_id = prior
    final_sem = sem.copy()
    final_id = ids.copy()
    prev_support = votes[prev_j, convert[prev_sem]].astype("i2")
    source_support = old[prev_j]
    different = prev_sem != sem[prev_j]
    # Revert a previous change only when original observations provide direct counterevidence.
    veto = (
        different
        & (source_support >= 2)
        & (source_support >= prev_support)
        & (winner[prev_j] != prev_sem)
    )
    accepted = ~veto
    final_sem[prev_j[accepted]] = prev_sem[accepted]
    final_id[prev_j[accepted]] = prev_id[accepted]
    locked = np.zeros(n, bool)
    locked[prev_j[accepted & different]] = True
    raw = (
        (~locked)
        & (winner != sem)
        & (best >= 3)
        & (old <= 1)
        & (best >= 3 * old + 2)
        & (best >= 0.79 * seen)
        & ~np.isin(sem, protected)
    )
    raw &= ~np.isin(sem, openings) | ((best >= 5) & (old == 0) & (best == seen))
    j = np.flatnonzero(raw)
    target = winner[j]
    own = ids[j].copy()
    # Estimate what the current instance actually contains using its original map, not GT.
    dominant = {}
    strength = {}
    for obj in np.unique(ids[j][ids[j] > 0]):
        counts = np.bincount(sem[ids == obj], minlength=int(codes.max()) + 1)
        c = int(np.argmax(counts))
        dominant[int(obj)] = c
        strength[int(obj)] = counts[c] / counts.sum()
    same_owner = np.array(
        [
            oid > 0 and dominant.get(int(oid)) == w and strength[int(oid)] >= 0.55
            for oid, w in zip(own, target)
        ],
        bool,
    )
    source_weak = (own <= 0) | np.isin(sem[j], weak)
    tree = cKDTree(xyz)
    g = surface_evidence(
        tree, xyz, colors, sem, ids, j, target, own, np.zeros(len(j), bool)
    )
    near = (g["target_n"] >= 3) & (g["target_dist"] <= 0.050) & (g["target_w"] >= 0.9)
    shape = (g["target_w"] >= 1.12 * g["old_w"]) & (
        (g["plane_target"] < 0.018) | (g["target_w"] >= 2 * g["old_w"])
    )
    add = near & shape & (source_weak | same_owner)
    # A pure semantic correction may repair a stray name inside its own established object.
    add |= (
        same_owner
        & (best[j] >= 4)
        & (old[j] == 0)
        & near
        & (g["target_w"] >= 0.85 * g["old_w"])
    )
    # Keep meaningful original IDs. Only fill unowned object points next to an unambiguous established owner of the winning word.
    added = j[add]
    new = target[add]
    assigned = final_id[added].copy()
    need = (assigned <= 0) & ~np.isin(new, stuff)
    for start in range(0, int(need.sum()), 6000):
        pos = np.flatnonzero(need)[start : start + 6000]
        at = added[pos]
        dist, ix = tree.query(xyz[at], k=np.arange(1, min(40, n) + 1))
        ct = np.abs(colors[ix].astype("i2") - colors[at, None].astype("i2")).mean(2)
        ok = (dist < 0.055) & (ct < 38) & (ids[ix] > 0) & (sem[ix] == new[pos, None])
        for q, p in enumerate(pos):
            hist = Counter(map(int, ids[ix[q][ok[q]]]))
            if hist:
                oid, num = hist.most_common(1)[0]
                if num >= max(4, 0.85 * sum(hist.values())):
                    assigned[p] = oid
    final_sem[added] = new
    final_id[added] = assigned
    # A previously unobserved gap can receive a class even when two physical owners remain ambiguous.
    for x in np.unique(sem):
        if not np.any(final_sem == x):
            back = sem == x
            final_sem[back] = sem[back]
            final_id[back] = ids[back]
    for obj in np.unique(ids[ids > 0]):
        if not np.any(final_id == obj):
            back = ids == obj
            final_sem[back] = sem[back]
            final_id[back] = ids[back]
    result = np.flatnonzero((final_sem != sem) | (final_id != ids)).astype("i4")
    measures = {
        "all_observed": int((seen > 0).sum()),
        "candidate_points": len(j),
        "rejected_previous": int(veto.sum()),
        "semantic_additions": len(added),
        "unowned_semantic_additions": int(np.sum(assigned <= 0)),
        "within_existing_id": int(same_owner[add].sum()),
    }
    return (result, final_sem[result], final_id[result]), measures


def decide(sem, ids, classes, strict, dense, recip, *, preserve_instance_ids=False):
    structural = {
        int(k)
        for k, w in classes.items()
        if norm(w) in {"wall", "floor", "ceiling", "unknown", "unlabeled", "unlabelled"}
    }
    openings = {
        int(k)
        for k, w in classes.items()
        if norm(w) in {"door", "window", "curtain", "shower curtain", "showercurtain"}
    }
    rword, rid = recip
    proposal, owner = dense
    # Preserve the last checked identity policy for pure ID swaps. A label can still be repaired independently.
    final = sem.copy()
    finalid = ids.copy()
    sid, stword, stowner = strict
    id_only = stword == sem[sid]
    finalid[sid[id_only]] = stowner[id_only]
    changed = np.flatnonzero(proposal != sem)
    old = sem[changed]
    new = proposal[changed]
    architectural = np.isin(old, list(structural))
    protected_opening = np.isin(old, list(openings)) & np.isin(new, list(openings))
    supported = rword[changed] == new
    # If a local name is a minority inside a stable original object, it may be repaired in place.
    own = ids[changed]
    same = np.zeros(len(changed), bool)
    for oid in np.unique(own[own > 0]):
        word, count = np.unique(sem[ids == oid], return_counts=True)
        k = int(count.argmax())
        if count[k] >= 0.75 * count.sum():
            ix = own == oid
            same[ix] = (new[ix] == word[k]) & (owner[changed[ix]] == oid)
    accept = architectural | protected_opening | supported | same
    q = changed[accept]
    final[q] = proposal[q]
    # A persistent named instance changes ownership only when both methods agree, including foreground/background cases.
    use_owner = (
        (ids[q] <= 0)
        | (owner[q] == ids[q])
        | ((rword[q] == proposal[q]) & (rid[q] == owner[q]))
        | np.isin(sem[q], list(structural))
        | protected_opening[accept]
    )
    finalid[q[use_owner]] = owner[q[use_owner]]
    for word in np.unique(sem):
        if not np.any(final == word):
            back = sem == word
            final[back] = sem[back]
            finalid[back] = ids[back]
    for obj in np.unique(ids[ids > 0]):
        if not np.any(finalid == obj):
            finalid[ids == obj] = obj
    if preserve_instance_ids:
        # A positive ID in the strict map survives subsequent semantic corrections.
        prior_owners = ids.copy()
        prior_owners[sid] = stowner
        established = prior_owners > 0
        finalid[established] = prior_owners[established]
    return final, finalid


def review_accuracy(
    v,
    xyz,
    registered,
    branches,
    classes,
    native,
    sensor,
    mdir,
    native_rows,
    open_rows,
    excluded,
    majority,
    strict,
    *,
    preserve_instance_ids=False,
):
    """Apply the two evidence checks independently and return exact edits to the source map."""
    stride = max(map(int, classes)) + 1

    def unpack(branch):
        rows, tags = branch
        return rows, tags % stride, tags // stride

    candidates = unpack(majority)
    prior = unpack(strict)
    reciprocal, geometry_stats = reciprocal_proposals(
        v,
        xyz,
        registered,
        branches,
        classes,
        native,
        sensor,
        mdir,
        native_rows,
        open_rows,
        excluded,
        candidates,
        prior[0],
    )
    dense, label_stats = dense_label_proposals(
        v,
        xyz,
        registered,
        branches,
        classes,
        native,
        sensor,
        mdir,
        native_rows,
        open_rows,
        excluded,
        prior,
    )

    def full(delta):
        rows, word, owner = delta
        sem = v["semantic_id"].copy()
        ids = v["instance_id"].copy()
        sem[rows] = word
        ids[rows] = owner
        return sem, ids

    sem, ids = decide(
        v["semantic_id"],
        v["instance_id"],
        classes,
        prior,
        full(dense),
        full(reciprocal),
        preserve_instance_ids=preserve_instance_ids,
    )
    rows = np.flatnonzero((sem != v["semantic_id"]) | (ids != v["instance_id"])).astype(
        "i4"
    )
    return (
        rows,
        sem[rows],
        ids[rows],
        {"geometry": geometry_stats, "labels": label_stats},
    )
