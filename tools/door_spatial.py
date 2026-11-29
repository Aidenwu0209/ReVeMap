"""Keep whole lost door panels or close a hole inside an already retained door."""

import numpy as np
from observed_color_guard import coordinates
from scipy.spatial import cKDTree


def close_holes(target_xyz, door_xyz):
    if len(door_xyz) < 40 or not len(target_xyz):
        return np.zeros(len(target_xyz), bool)
    center = np.median(door_xyz, axis=0)
    _, _, axes = np.linalg.svd(door_xyz - center, full_matrices=False)
    planar = axes[:2].T
    dense = (door_xyz - center) @ planar
    _cells, indices = np.unique(
        np.floor(dense / 0.035).astype("i4"), axis=0, return_index=True
    )
    if len(indices) < 8:
        return np.zeros(len(target_xyz), bool)
    d, near = cKDTree(door_xyz[indices]).query(target_xyz, k=min(24, len(indices)))
    delta = dense[indices[near]] - (target_xyz - center)[:, None, :] @ planar
    angle = np.arctan2(delta[:, :, 1], delta[:, :, 0])
    # A set confined to one half-plane is an outside boundary, not an enclosed hole.
    angle = np.where(d <= 0.18, angle, np.nan)
    angles = np.sort(angle, axis=1)
    count = np.isfinite(angles).sum(1)
    gap = np.where(
        np.isfinite(np.diff(angles, axis=1)), np.diff(angles, axis=1), 0
    ).max(1)
    wrap = (
        2 * np.pi
        + angles[:, 0]
        - angles[np.arange(len(count)), np.maximum(0, count - 1)]
    )
    return (count >= 5) & (np.maximum(gap, wrap) < np.deg2rad(160)) & (d[:, 0] <= 0.12)


def filter_restore(
    native,
    tight,
    native_classes,
    refined_classes,
    base_sem,
    base_inst,
    idx,
    inst,
    objects,
):
    n = len(native)
    rc = {v: int(k) for k, v in refined_classes.items()}
    nc = {v: int(k) for k, v in native_classes.items()}
    orig = native["semantic_id"]
    oid = native["instance_id"]
    prior = base_sem[:n]
    door = rc["door"]
    if not len(idx):
        return idx, inst, []
    x = coordinates(native)
    y = coordinates(tight)
    tree = cKDTree(x)
    valid = np.zeros(len(tight), bool)
    tags = np.zeros(len(tight), "i4")
    tags[idx] = inst
    audit = []
    for ob in objects:
        tag = ob["native_id"]
        domain = (orig == nc["door"]) & (oid == tag)
        restore = np.flatnonzero(domain & (tags[:n] == ob["output_id"]))
        if len(restore) == 0:
            continue
        old = np.flatnonzero(domain & (prior == door))
        # Small stray door patches do not constitute a surviving door instance.
        erased = len(old) <= max(24, 0.025 * domain.sum())
        d, near = tree.query(y[restore], k=5, workers=1)
        main_support = (domain[near].sum(1) >= 4) & (d[:, -1] <= 0.05)
        if erased:
            keep = main_support
            mode = "lost_panel"
        else:
            keep = main_support & close_holes(y[restore], y[old])
            mode = "enclosed_hole"
        selected = restore[keep]
        if len(selected) < 24:
            continue
        valid[selected] = True
        audit.append(
            {
                **ob,
                "mode": mode,
                "spatially_retained": len(selected),
                "original_tight_door": len(old),
            }
        )
    # Keep an orphan or added point only if three surviving primary samples agree.
    halo = idx[(idx >= n) | ((idx < n) & (oid[np.minimum(idx, n - 1)] <= 0))]
    if len(halo) and valid[:n].any():
        anchors = np.flatnonzero(valid[:n])
        d, j = cKDTree(y[anchors]).query(y[halo], k=3)
        same = np.all(tags[anchors[j]] == tags[halo, None], axis=1)
        valid[halo[(d[:, -1] <= 0.065) & same]] = True
    take = valid[idx]
    return idx[take], inst[take], audit
