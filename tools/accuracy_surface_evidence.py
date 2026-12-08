"""Resolve competing map labels with votes for both hypotheses and local surface evidence."""

import cv2
import numpy as np
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from split_observed_instances import matching_masks
from view_consensus import SMALL, UNNAMED, digest, norm, owner_code, visible


def pose_cells(branches, frames):
    result = []
    for _, _, poses in branches:
        representatives = []
        cells = {}
        for f in frames:
            if f not in poses:
                continue
            p = poses[f][:3, 3]
            distances = (
                np.linalg.norm(np.array(representatives) - p, axis=1)
                if representatives
                else []
            )
            if len(distances) and np.min(distances) < 0.085:
                k = int(np.argmin(distances))
            else:
                k = len(representatives)
                representatives.append(p.copy())
            cells[f] = k
        result.append(cells)
    return result


def mark(a, ix, cell):
    if len(ix):
        a[ix, cell // 64] |= np.uint64(1) << np.uint64(cell % 64)


def pop(a):
    raw = (
        np.ascontiguousarray(a).view("u1").reshape(len(a), -1)
        if len(a)
        else np.empty((0, 0), "u1")
    )
    return (
        np.array([i.bit_count() for i in range(256)], "u1")[raw]
        .sum(axis=1)
        .astype("i4")
    )


def surface_evidence(tree, xyz, rgb, labels, ids, rows, target, owners, same_object):
    """Measure original and candidate support among neighboring surfaces, including other original fragments."""
    names = (
        "target_w",
        "old_w",
        "target_n",
        "old_n",
        "plane_target",
        "old_plane",
        "planar",
        "target_dist",
        "old_dist",
    )
    if not len(rows):
        return {k: np.empty(0, "f4") for k in names}
    parts = {k: [] for k in names}
    for start in range(0, len(rows), 5000):
        j = rows[start : start + 5000]
        want = target[start : start + len(j)]
        own = owners[start : start + len(j)]
        same = same_object[start : start + len(j)]
        dist, near = tree.query(xyz[j], k=np.arange(1, min(56, len(xyz)) + 1))
        delta = xyz[near] - xyz[j, None]
        color = np.abs(rgb[near].astype("i2") - rgb[j, None].astype("i2")).mean(2)
        valid = (near != j[:, None]) & (dist <= 0.080) & (color <= 54)
        target_mask = (
            np.where(
                same[:, None], ids[near] == own[:, None], labels[near] == want[:, None]
            )
            & valid
        )
        old_mask = (
            np.where(
                same[:, None],
                ids[near] == ids[j, None],
                labels[near] == labels[j, None],
            )
            & valid
        )
        weights = np.exp(-np.square(dist / 0.035) - np.square(color / 30)) * valid

        def plane(mask, weights=weights, delta=delta):
            # Local point-to-plane residual of each competing surface. A thin sheet requires two tangential directions.
            wm = weights * mask
            s = wm.sum(1)
            center = (wm[:, :, None] * delta).sum(axis=1) / np.maximum(s, 1e-9)[:, None]
            dd = delta - center[:, None]
            cov = (
                np.einsum("nki,nkj,nk->nij", dd, dd, wm, optimize=True)
                / np.maximum(s, 1e-9)[:, None, None]
            )
            vals, axes = np.linalg.eigh(cov)
            res = np.abs((center * axes[:, :, 0]).sum(1))
            ok = (
                (mask.sum(1) >= 4)
                & (vals[:, 1] > 1e-6)
                & (vals[:, 0] < 0.24 * vals[:, 1])
            )
            return np.where(ok, res, 0.10), ok

        rp, ok = plane(target_mask)
        ro, _ = plane(old_mask)
        for key, array in zip(
            names,
            [
                (weights * target_mask).sum(1),
                (weights * old_mask).sum(1),
                target_mask.sum(1),
                old_mask.sum(1),
                rp,
                ro,
                ok,
                np.where(target_mask, dist, 1).min(1),
                np.where(old_mask, dist, 1).min(1),
            ],
        ):
            parts[key].append(array)
    return {k: np.concatenate(v) for k, v in parts.items()}


def reciprocal_proposals(
    v,
    xyz,
    observed,
    branches,
    classes,
    native_classes,
    sensor_path,
    maskdir,
    native_rows,
    open_rows,
    excluded,
    candidates,
    previous_strict,
):
    labels = v["semantic_id"].astype("i4")
    ids = v["instance_id"].astype("i4")
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")])
    available = {norm(w): int(i) for i, w in classes.items()}
    native_names = {norm(w) for w in native_classes.values()}
    lut = np.full(max(map(int, native_classes)) + 1, -1, "i4")
    for k, w in native_classes.items():
        if norm(w) not in UNNAMED:
            lut[int(k)] = available.get(norm(w), -1)
    stride = max(map(int, classes)) + 1
    fs = {int(r["frame_id"]): r for r in native_rows}
    bank = sorted((set(fs) | set(open_rows)) - set(excluded))
    if len(bank) > 120:
        bank = [bank[i] for i in np.linspace(0, len(bank) - 1, 120, dtype=int)]
    cells = pose_cells(branches, bank)
    j, proposed, owners = candidates
    count = len(j)
    slot = np.full(len(v), -1, "i4")
    slot[j] = np.arange(count, dtype="i4")
    nwords = max(1, (len(bank) + 63) // 64)
    votes = {
        k: np.zeros((count, nwords), "u8")
        for k in ("yes", "old", "other", "open_yes", "open_old", "id_yes", "id_old")
    }
    cam = AlignedSensor(sensor_path)
    frames_used = 0
    try:
        for f in bank:
            depth = cam.depth(f)
            photo = cam.color(f).reshape(-1, 3)
            sn = None
            if f in fs:
                path = maskdir / "frames" / f"{f:06d}.npz"
                if digest(path) != fs[f]["mask_sha256"]:
                    raise ValueError("Camera mask digest differs")
                with np.load(path) as z:
                    sem, score = cam.align_mask(z["semantic"], z["confidence"])
                    inst, _ = cam.align_mask(z["local_instance"], z["confidence"])
                cat = lut[sem.astype("i4")]
                ss = sem.astype("f4")
                interior = (
                    (cv2.erode(ss, SMALL) == cv2.dilate(ss, SMALL))
                    & (score >= 0.72)
                    & (cat >= 0)
                )
                local = inst.astype("f4")
                iid_in = (cv2.erode(local, SMALL) == cv2.dilate(local, SMALL)) & (
                    inst > 0
                )
                sn = True
            paired = []
            for path, rec in open_rows.get(f, []):
                for terms, _, mask in matching_masks(path, rec, cam):
                    codes = [
                        available[norm(t)]
                        for t in terms
                        if norm(t) in available and norm(t) not in UNNAMED
                    ]
                    if codes:
                        paired.append(
                            (
                                codes,
                                cv2.erode(mask.astype("u1"), SMALL)
                                .ravel()
                                .astype(bool),
                            )
                        )
            for bi, (lo, hi, poses) in enumerate(branches):
                if f not in poses or hi <= lo:
                    continue
                rows, px = visible(
                    observed[lo:hi], poses[f], cam, depth, photo, rgb, lo
                )
                cell = cells[bi][f]
                if not len(rows):
                    continue
                pending = slot[rows]
                valid = pending >= 0
                idx = pending[valid]
                uv = px[valid]
                obj = rows[valid]
                if sn:
                    inside = interior.ravel()[uv]
                    word = cat.ravel()[uv]
                    yes = word == proposed[idx]
                    old = word == labels[obj]
                    mark(votes["yes"], idx[inside & yes], cell)
                    mark(votes["old"], idx[inside & old], cell)
                    mark(votes["other"], idx[inside & ~old & ~yes], cell)
                    # Associate each native image instance against stable original 3D anchors of the same class.
                    idgood = (
                        inside
                        & iid_in.ravel()[uv]
                        & (labels[obj] == proposed[idx])
                        & yes
                    )
                    if idgood.any():
                        ks = (
                            inst.ravel()[uv[idgood]].astype("i8") * stride
                            + word[idgood]
                        )
                        uniq = np.unique(ks)
                        native_key = (
                            inst.ravel()[px].astype("i8") * stride + cat.ravel()[px]
                        )
                        flat = interior.ravel()[px] & iid_in.ravel()[px]
                        for k in uniq:
                            img = flat & (native_key == k)
                            s = int(k % stride)
                            w = owner_code(
                                rows[img], px[img], labels, ids, (s,), stride
                            )
                            if w < 0:
                                continue
                            dest = w // stride
                            pos = idx[idgood][ks == k]
                            mark(votes["id_yes"], pos[owners[pos] == dest], cell)
                            mark(votes["id_old"], pos[ids[j[pos]] == dest], cell)
                for codes, inside in paired:
                    sel = inside[uv]
                    if not np.any(sel):
                        continue
                    pos = idx[sel]
                    old = labels[j[pos]]
                    want = proposed[pos]
                    yes = np.isin(want, codes)
                    no = np.isin(old, codes)
                    mark(votes["open_yes"], pos[yes & ~no], cell)
                    mark(votes["open_old"], pos[no & ~yes], cell)
            frames_used += 1
    finally:
        cam.close()
    tree = cKDTree(xyz)
    same = labels[j] == proposed
    g = surface_evidence(tree, xyz, rgb, labels, ids, j, proposed, owners, same)
    # An occupied view bin supporting both names never contributes a positive margin.
    yup = votes["yes"] | votes["open_yes"]
    oldvotes = votes["old"] | votes["open_old"]
    yes = pop(yup & ~oldvotes)
    no = pop(oldvotes)
    other = pop(votes["other"] & ~yup)
    op = pop(votes["open_yes"])
    old_open = pop(votes["open_old"])
    owner_yes = pop(votes["id_yes"] & ~votes["id_old"])
    owner_no = pop(votes["id_old"])
    was_strict = np.isin(j, previous_strict)
    protected = np.array(
        [int(k) for k, w in classes.items() if norm(w) not in native_names | UNNAMED],
        dtype=int,
    )
    delicate = np.array(
        [
            int(k)
            for k, w in classes.items()
            if norm(w)
            in {"door", "window", "curtain", "showercurtain", "shower curtain"}
        ],
        dtype=int,
    )
    # Compare all neighbors' original labels, even when fragmented into multiple instance IDs.
    near = (g["target_n"] >= 3) & (g["target_dist"] <= 0.043) & (g["target_w"] >= 1.1)
    shape = (g["target_w"] >= 1.25 * g["old_w"]) & (
        (g["plane_target"] <= 0.017) | (g["target_w"] >= 2.4 * g["old_w"])
    )
    reliable = (
        (yes >= 3) & (yes >= 3 * no + 2) & (yes >= 2 * other + 1) & (old_open == 0)
    )
    semantic = ~same & ~np.isin(labels[j], protected) & reliable & near & shape
    occupied = (ids[j] > 0) & (ids[j] != owners)
    semantic &= ~occupied | (
        (no == 0)
        & (op >= 2)
        & (g["target_w"] >= 2 * g["old_w"])
        & (g["plane_target"] < 0.015)
    )
    semantic &= ~np.isin(labels[j], delicate) | ((yes >= 4) & (no == 0) & (other == 0))
    # Same-name ownership is evaluated separately. Distinct local image instances disambiguate adjacent objects.
    identity = same & (
        (was_strict & (owner_no == 0))
        | (
            (owner_yes >= 3)
            & (owner_no == 0)
            & near
            & (g["target_w"] >= 0.6 * g["old_w"])
        )
    )
    accept = semantic | identity

    def bounded(rows, words, own):
        keep = np.ones(len(rows), bool)
        for src in np.unique(ids[rows][ids[rows] > 0]):
            index = ids[rows] == src
            outgoing = index & (own != src)
            if outgoing.sum() > 0.18 * np.sum(ids == src):
                keep[outgoing] = False
        for src in np.unique(labels[rows]):
            outgoing = (labels[rows] == src) & (words != src) & keep
            if outgoing.sum() and outgoing.sum() >= np.sum(labels == src):
                keep[outgoing] = False
        return rows[keep], words[keep], own[keep]

    base = bounded(j[accept], proposed[accept], owners[accept])
    return base, {
        "frames": frames_used,
        "pose_cells": [len(set(c.values())) for c in cells],
        "original_votes_opposed": int((~same & (no > 0)).sum()),
        "semantic_proposals": int(semantic.sum()),
        "identity_proposals": int(identity.sum()),
    }
