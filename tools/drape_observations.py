"""Optional correction of drapes mislabeled as doors on registered measured surfaces."""

import numpy as np
from curtain_support import continuous_backdrop
from heavy_rgbd_camera import view_groups
from scipy.spatial import cKDTree
from view_consensus import visible


def count_votes(reg, branches, cam, source, frames, colors, w, cls, ids):
    """Deduplicate poses and streams. A conflicting door observation is a veto."""
    from scipy.ndimage import minimum_filter

    sel = [
        (np.flatnonzero(w[lo:hi] == cls["door"]) + lo, poses)
        for lo, hi, poses in branches
    ]
    buffers = np.zeros((2, len(w)), "u4")
    groups = view_groups(branches, frames)
    for fs in groups:
        pos = []
        neg = []
        for f in fs:
            a = source.read(f)
            image = a["semantic"]
            cf = a["confidence"]
            cloth = (image == ids["curtain"]) & (cf >= 0.3)
            door = (image == ids["door"]) & (cf >= 0.3)
            if not (cloth.any() or door.any()):
                continue
            inner = minimum_filter(cloth, size=5, mode="nearest").ravel()
            for j, poses in sel:
                if not len(j) or f not in poses:
                    continue
                loc, px = visible(
                    reg[j],
                    poses[f],
                    cam,
                    a["depth"],
                    a["color"].reshape(-1, 3),
                    colors[j],
                    0,
                )
                got = j[loc]
                pos.append(got[inner[px]])
                neg.append(got[door.ravel()[px]])
        if pos:
            p = np.unique(np.concatenate(pos))
            m = np.unique(np.concatenate(neg))
            buffers[0, p] += 1
            buffers[1, m] += 1

    return buffers


def propose(
    reg,
    branches,
    colors,
    w,
    owners,
    grounded,
    door,
    curtain,
    positive,
    negative,
    *,
    radius=0.11,
    votes=1,
):
    """Use an existing curtain ID. Never cross a stream, a protected name or a witnessed door."""
    empty = np.empty(0, "i4")
    valid = (w == door) & (grounded <= 0) & (negative == 0)
    if not np.any(valid & (positive >= votes)) or door == curtain:
        return empty, empty
    broad, _ = continuous_backdrop(
        reg, colors, branches, w, np.flatnonzero(valid), curtain
    )
    targets = []
    labels = []
    for lo, hi, _ in branches:
        candidates = broad[(broad >= lo) & (broad < hi)]
        anchors = np.flatnonzero((w[lo:hi] == curtain) & (owners[lo:hi] > 0)) + lo
        if len(anchors) < 5 or not len(candidates):
            continue
        direct = positive[candidates] >= votes
        accept = direct.copy()
        if radius > 0:
            for k in np.unique(owners[candidates[direct]]):
                if k <= 0:
                    continue
                members = owners[candidates] == k
                seeds = candidates[members & direct]
                if len(seeds) < 8:
                    continue
                other = np.flatnonzero(members & ~direct)
                j = candidates[other]
                if not len(j):
                    continue
                d, ix = cKDTree(reg[seeds]).query(reg[j], k=8)
                agree = (
                    np.linalg.norm(
                        colors[seeds[ix]].astype("f4") - colors[j, None], axis=2
                    )
                    < 44
                )
                accept[other] = ((d <= radius) & agree).sum(axis=1) >= 5
        rows = candidates[accept]
        if not len(rows):
            continue
        d, ix = cKDTree(reg[anchors]).query(reg[rows], k=5)
        same = owners[anchors[ix]] == owners[anchors[ix[:, 0]], None]
        similar = (
            np.linalg.norm(
                colors[anchors[ix]].astype("f4") - colors[rows, None], axis=2
            )
            < 72
        )
        keep = ((d <= 0.22) & same & similar).sum(axis=1) >= 4
        # Nearby fabric can include a mislabeled trim or a post. Require an
        # object dominated by the target name and compatible chromaticity.
        targets_here = owners[anchors[ix[:, 0]]]
        for target in np.unique(targets_here[keep]):
            members = anchors[owners[anchors] == target]
            group = targets_here == target
            if len(members) < 32 or len(members) < 0.7 * np.count_nonzero(
                owners[lo:hi] == target
            ):
                keep[group] = False
                continue
            camera_rgb = colors[members].astype("f4")
            ref = np.median(
                camera_rgb / np.maximum(camera_rgb.max(axis=1, keepdims=True), 32),
                axis=0,
            )
            candidate = colors[rows[group]].astype("f4")
            diff = (
                candidate / np.maximum(candidate.max(axis=1, keepdims=True), 32) - ref
            )
            keep[group] &= np.linalg.norm(diff, axis=1) <= 0.32
        targets.append(rows[keep])
        labels.append(owners[anchors[ix[keep, 0]]])
    if not targets:
        return empty, empty
    return np.concatenate(targets), np.concatenate(labels)
