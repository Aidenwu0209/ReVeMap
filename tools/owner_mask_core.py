"""Review mixed object surfaces using mask interiors from separated RGB-D views."""

import cv2
import numpy as np
from heavy_rgbd_camera import STRUCTURE, WEAK, view_groups, word_lookup
from view_consensus import visible


def owner_surface(vertices, classes):
    """Only ambiguous, unnamed points already owned by a stable object are writable."""
    names = vertices["semantic_id"]
    ids = vertices["instance_id"]
    weak = np.array(
        [
            int(k)
            for k, name in classes.items()
            if name.casefold().strip() in STRUCTURE | WEAK | {"otherfurniture"}
        ],
        dtype=np.int32,
    )
    anchor = np.zeros(len(vertices), dtype=np.int32)
    if not len(vertices):
        return anchor
    owners, inv, total = np.unique(ids, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    codes, w = np.unique(names, return_inverse=True)
    counts = np.bincount(
        inv * len(codes) + w.ravel(), minlength=len(owners) * len(codes)
    ).reshape(len(owners), -1)
    top = codes[counts.argmax(1)]
    allowed = (
        (owners > 0)
        & (counts.max(1) >= np.maximum(100, total * 0.70))
        & ~np.isin(top, weak)
    )
    sel = (
        allowed[inv]
        & np.isin(names, weak)
        & (vertices["grounded_name_id"] <= 0)
        & (vertices["naming_support"] <= 0)
    )
    anchor[sel] = top[inv[sel]]
    return anchor


def review_interiors(
    vertices,
    classes,
    native,
    positions,
    branches,
    camera,
    frames,
    cache,
    *,
    alternates=None,
):
    """Require depth, RGB and interior support. A pose suggestion must agree with the original."""
    proposals = owner_surface(vertices, classes)
    lut = word_lookup(native, classes)
    loc = np.flatnonzero(proposals > 0)
    votes = np.zeros(len(vertices), "i4")
    veto = votes.copy()
    seen = votes.copy()
    corrected = votes.copy()
    if not len(loc):
        return proposals, votes, seen, veto, corrected
    streams = []
    for lo, hi, poses in branches:
        selected = loc[(loc >= lo) & (loc < hi)]
        streams.append(
            (
                selected,
                positions[selected],
                np.column_stack(
                    [vertices[k][selected] for k in ("red", "green", "blue")]
                ),
                poses,
            )
        )
    window = np.ones((5, 5), "u1")
    for group in view_groups(branches, frames):
        yes = np.zeros(len(vertices), bool)
        no = np.zeros(len(vertices), bool)
        used = np.zeros(len(vertices), bool)
        unadjusted = np.zeros(len(vertices), bool)
        for f in group:
            obs = cache.read(f)
            depth = obs["depth"]
            rgb = obs["color"].reshape(-1, 3)
            inst = obs["instance"]
            code = obs["semantic"]
            good = (
                (obs["confidence"] >= 0.60)
                & (inst > 0)
                & (cv2.erode(inst, window) == cv2.dilate(inst, window))
                & (cv2.erode(code, window) == cv2.dilate(code, window))
            )
            mapped = lut[np.minimum(code, len(lut) - 1)]
            good &= (code < len(lut)) & (mapped > 0)
            for branch, (indices, pts, colors, poses) in enumerate(streams):
                if f not in poses or not len(indices):
                    continue

                def ballot(
                    pose,
                    pts=pts,
                    depth=depth,
                    rgb=rgb,
                    colors=colors,
                    good=good,
                    indices=indices,
                    mapped=mapped,
                ):
                    rows, pixels = visible(pts, pose, camera, depth, rgb, colors, 0)
                    k = good.ravel()[pixels]
                    j = indices[rows[k]]
                    return j, mapped.ravel()[pixels[k]] == proposals[j]

                j, support = ballot(poses[f])
                used[j] = True
                no[j[~support]] = True
                win = j[support]
                unadjusted[win] = True
                if branch == 0 and alternates is not None and f in alternates:
                    b, ok = ballot(alternates[f])
                    no[b[~ok]] = True
                    win = np.intersect1d(win, b[ok], assume_unique=True)
                yes[win] = True
        seen += used
        veto += no
        votes += unadjusted & ~no
        corrected += yes & ~no
    return proposals, votes, seen, veto, corrected


def supported(proposals, votes, seen, veto, *, minimum=2):
    return (proposals > 0) & (votes >= minimum) & (votes >= 0.8 * seen) & (veto == 0)


def off_plane(
    vertices, positions, proposals, classes, *, distance=0.028, proposed_ids=None
):
    """Reject mask spill on a local wall or floor by fitting the neighbouring support plane."""
    from scipy.spatial import cKDTree

    keep = np.zeros(len(vertices), bool)
    original = vertices["semantic_id"]
    ids = vertices["instance_id"]
    if positions.shape != (len(vertices), 3):
        raise ValueError("Expected one 3D position per measured vertex")
    candidates = np.flatnonzero(proposals > 0)
    for code in np.unique(original[candidates]):
        loc = candidates[original[candidates] == code]
        if classes[str(code)].strip().casefold() not in STRUCTURE:
            keep[loc] = True
            continue
        surface = np.flatnonzero((original == code) & (ids <= 0))
        if len(surface) < 24:
            continue
        tree = cKDTree(positions[surface])
        for start in range(0, len(loc), 2048):
            ix = loc[start : start + 2048]
            d, near = tree.query(positions[ix], k=24)
            neighbors = positions[surface[near]]
            center = neighbors.mean(1)
            x = neighbors - center[:, None]
            vals, vecs = np.linalg.eigh(x.transpose(0, 2, 1) @ x / 24)
            sd = np.sqrt(np.maximum(vals[:, 0], 0))
            separation = np.abs(((positions[ix] - center) * vecs[:, :, 0]).sum(1))
            okay = (
                (vals[:, 1] > 0.000025)
                & (sd < 0.015)
                & (d[:, -1] < 0.24)
                & (separation > distance + sd * 2)
            )
            keep[ix[okay]] = True
    targets = ids if proposed_ids is None else proposed_ids
    for oid, word in np.unique(
        np.column_stack((targets[keep], proposals[keep])), axis=0
    ):
        test = np.flatnonzero((targets == oid) & (proposals == word) & keep)
        anchor = np.flatnonzero((ids == oid) & (original == word))
        if not len(anchor):
            keep[test] = False
            continue
        d, _ = cKDTree(positions[anchor]).query(positions[test], k=[3])
        keep[test[d[:, 0] > 0.07]] = False
    return keep
