"""Accumulate semantic evidence only on disputed vertices, using cached masks for each camera position."""

from collections import defaultdict

import cv2
import numpy as np
from accuracy_surface_evidence import pose_cells
from render_observed_camera import AlignedSensor
from split_observed_instances import matching_masks
from surface_graph import OPENINGS, UNNAMED
from view_consensus import digest, visible


def semantic_support(
    vertices,
    registered,
    branches,
    classes,
    native,
    sensor,
    maskdir,
    native_rows,
    open_rows,
    excluded,
    rows,
    wanted,
):
    names = {n.strip().casefold(): int(i) for i, n in classes.items()}
    if not len(rows):
        return np.zeros((0, 3), "u2")
    native_lut = np.full(max((int(k) for k in native), default=-1) + 1, -1, "i4")
    for k, n in native.items():
        n = n.strip().casefold()
        if int(k) >= 0 and n not in UNNAMED:
            native_lut[int(k)] = names.get(n, -1)
    bank = {int(r["frame_id"]): r for r in native_rows}
    frames = sorted((set(bank) | set(open_rows)) - set(excluded))
    if len(frames) > 160:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 160, dtype=int)]
    pose_groups = pose_cells(branches, frames)
    colors = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    votes = np.zeros((len(rows), 3), "u2")
    kernel = np.ones((3, 3), "u1")
    cam = AlignedSensor(sensor)
    try:
        for side, (lo, hi, poses) in enumerate(branches):
            subset = np.flatnonzero((rows >= lo) & (rows < hi))
            jrows = rows[subset]
            if not len(subset):
                continue
            pos = registered[jrows]
            col = colors[jrows]
            old = vertices["semantic_id"][jrows]
            order = defaultdict(list)
            for f, group in pose_groups[side].items():
                order[group].append(f)
            for fs in order.values():
                choice = np.full(len(subset), -1, "i4")
                conflict = np.zeros(len(subset), bool)
                for f in fs:
                    dep = cam.depth(f)
                    photo = cam.color(f).reshape(-1, 3)
                    j, px = visible(pos, poses[f], cam, dep, photo, col, 0)
                    if not len(j):
                        continue
                    word = np.full(len(j), -1, "i4")
                    if f in bank:
                        fp = maskdir / "frames" / f"{f:06d}.npz"
                        if digest(fp) != bank[f]["mask_sha256"]:
                            raise ValueError("Camera mask digest differs")
                        with np.load(fp) as z:
                            ss, confidence = cam.align_mask(
                                z["semantic"], z["confidence"]
                            )
                        raw = ss.astype("f4")
                        inside = (cv2.erode(raw, kernel) == cv2.dilate(raw, kernel)) & (
                            confidence >= 0.74
                        )
                        codes = ss.ravel()[px].astype("i4")
                        ok = (
                            inside.ravel()[px]
                            & (codes >= 0)
                            & (codes < len(native_lut))
                        )
                        word[ok] = native_lut[codes[ok]]
                    for fp, rec in open_rows.get(f, []):
                        for terms, _, mask in matching_masks(fp, rec, cam):
                            words = {
                                names[t.strip().casefold()]
                                for t in terms
                                if t.strip().casefold() in names
                                and t.strip().casefold() not in UNNAMED
                            }
                            if len(words) != 1:
                                continue
                            val = next(iter(words))
                            ix = np.flatnonzero(
                                cv2.erode(mask.astype("u1"), kernel).ravel()[px]
                            )
                            was = word[ix]
                            word[ix[was == -1]] = val
                            word[ix[(was != -1) & (was != val)]] = -2
                    valid = word >= 0
                    where = j[valid]
                    seen = word[valid]
                    conflict[where] |= (choice[where] >= 0) & (choice[where] != seen)
                    choice[where] = seen
                valid = (choice >= 0) & ~conflict
                yes = choice == wanted[subset]
                prior = choice == old
                votes[subset, 0] += valid & yes
                votes[subset, 1] += valid & ~yes & prior
                votes[subset, 2] += valid & ~yes & ~prior
    finally:
        cam.close()
    return votes


def checked_candidates(
    vertices, classes, proposal, visual, agree, opposition, conservative
):
    rows, new, ids = proposal
    old = vertices["semantic_id"][rows]
    oldid = vertices["instance_id"][rows]
    weak = np.isin(
        old, [int(i) for i, w in classes.items() if w.strip().casefold() in UNNAMED]
    )
    opening = np.isin(
        new, [int(i) for i, w in classes.items() if w.strip().casefold() in OPENINGS]
    )
    s, o, other = visual.astype("i4").T
    # Keep a repeated, incompatible third term as counterevidence as well.
    no = o + other
    opposed = (no >= 2) & (no >= s + 1)
    strong = (s >= 2) & (s >= 2 * no + 1)
    support = (s >= 1) & (s > no)
    paths = (agree >= 2) & (agree >= 2 * opposition + 1)
    stable = vertices["semantic_id"]
    unique, idx = np.unique(stable, return_inverse=True)
    instances, ic = np.unique(
        np.maximum(0, vertices["instance_id"]), return_inverse=True
    )
    keys = ic.ravel().astype("i8") * len(unique) + idx.ravel()
    pairs, cnt = np.unique(keys, return_counts=True)
    owner = np.searchsorted(instances, np.maximum(0, ids))
    wanted = owner.astype("i8") * len(unique) + np.searchsorted(unique, new)
    at = np.searchsorted(pairs, wanted)
    safe = np.minimum(at, len(pairs) - 1)
    share = (
        np.where((at < len(pairs)) & (pairs[safe] == wanted), cnt[safe], 0)
        / np.bincount(ic.ravel())[owner]
    )
    consistent = (ids > 0) & (share >= 0.55)
    named = (new != old) & ~weak & ~opposed
    fill = weak & (strong | (support & paths))
    named &= ~opening | strong | (support & consistent)
    if conservative:
        named &= support | paths | ((oldid > 0) & consistent)
        fill &= strong
    word_ok = named | fill
    assign = (
        (oldid <= 0) & (ids > 0) & (share >= 0.50) & ~opposed & ((old == new) | word_ok)
    )
    if conservative:
        assign &= support | paths
    old_code = np.searchsorted(unique, old)
    was = np.bincount(idx.ravel(), minlength=len(unique))
    ex = np.bincount(old_code[word_ok], minlength=len(unique))
    word_ok &= ex[old_code] < was[old_code]
    assign &= (old == new) | word_ok
    use = word_ok | assign
    return (
        rows[use],
        np.where(word_ok[use], new[use], old[use]),
        np.where(assign[use], ids[use], oldid[use]),
    )
