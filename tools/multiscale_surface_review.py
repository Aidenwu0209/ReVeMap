"""Review unowned background islands against measured, same-object surfaces."""

import numpy as np
from scipy.spatial import cKDTree

BACKGROUND = {
    "wall",
    "floor",
    "ceiling",
    "unknown",
    "unlabeled",
    "unlabelled",
    "void",
    "unclassified",
    "",
}


def _mask_ballots(
    indices, pixels, aligned, shape, words, owners, lookup, eligible, background
):
    """Use dominant named instances inside eroded mask boundaries."""
    import cv2

    regions, terms, confidence = aligned
    labels = regions.reshape(shape).astype("f4")
    kernel = np.ones((3, 3), "u1")
    interior = (cv2.erode(labels, kernel) == cv2.dilate(labels, kernel)).ravel()
    good = interior[pixels] & (confidence[pixels] >= 0.32) & (regions[pixels] > 0)
    idx, px = indices[good], pixels[good]
    masks = regions[px]
    for region in np.unique(masks):
        which = np.flatnonzero(masks == region)
        j = idx[which]
        if len(j) < 16 or not eligible[j].any():
            continue
        _, first = np.unique(px[which], return_index=True)
        refs = j[first]
        refs = refs[(owners[refs] > 0) & ~background[refs]]
        if len(refs) < max(12, 0.15 * len(first)):
            continue
        pairs, counts = np.unique(
            np.column_stack([owners[refs], words[refs]]), axis=0, return_counts=True
        )
        best = counts.argmax()
        if counts[best] < max(12, 0.8 * len(refs)):
            continue
        owner, term = pairs[best]
        raw = terms[px[which]]
        same = (raw >= 0) & (raw < len(lookup))
        same[same] = lookup[raw[same]] == term
        keep = j[eligible[j] & same]
        if len(keep):
            yield np.column_stack(
                (keep, np.full_like(keep, owner), np.full_like(keep, term))
            )


def capture(vertices, classes, native, positions, branches, camera, frames, load_masks):
    """Build mask proposals with one vote per spatial camera group."""
    from dense_mask_ownership import collapse_group
    from heavy_rgbd_camera import view_groups, word_lookup
    from registered_mask_association import _aligned_masks
    from view_consensus import visible

    words, owners = vertices["semantic_id"], vertices["instance_id"]
    background = np.isin(
        words,
        [
            int(k)
            for k, name in classes.items()
            if name.strip().casefold() in BACKGROUND
        ],
    )
    eligible = background & (owners <= 0)
    if "grounded_name_id" in vertices.dtype.names:
        eligible &= vertices["grounded_name_id"] <= 0
    lookup = word_lookup(native, classes)
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    seen = np.zeros(len(vertices), "i4")
    proposals = []
    for group in view_groups(branches, frames):
        observations = []
        for frame in group:
            depth = camera.depth(frame)
            photo = camera.color(frame).reshape(-1, 3)
            aligned = _aligned_masks(camera, load_masks(frame), depth.shape)
            projected = [
                visible(positions[lo:hi], poses[frame], camera, depth, photo, rgb, lo)
                for lo, hi, poses in branches
                if frame in poses
            ]
            idx, px = (np.concatenate(col) for col in zip(*projected))
            votes = list(
                _mask_ballots(
                    idx,
                    px,
                    aligned,
                    depth.shape,
                    words,
                    owners,
                    lookup,
                    eligible,
                    background,
                )
            )
            observations.append((idx[eligible[idx]], votes))
        observed, ballots = collapse_group(observations)
        seen[observed] += 1
        if len(ballots):
            proposals.append(ballots)
    rows = np.concatenate(proposals) if proposals else np.empty((0, 3), "i4")
    pairs, votes = np.unique(rows, axis=0, return_counts=True)
    return {"pairs": pairs, "votes": votes.astype("i4"), "seen": seen[pairs[:, 0]]}


def _surface_graph(vertices, inverse, cells, proposals):
    """Estimate support at 5, 10 and 20 cm, downweighting redundant points per cell."""
    points = np.column_stack([vertices[k] for k in "xyz"])
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")]).astype("f4")
    owners = vertices["instance_id"]
    words = vertices["semantic_id"]
    # One measured representative per cell prevents sampling density from dominating.
    deviation = np.linalg.norm(points - cells[inverse], axis=1)
    order = np.lexsort((deviation, inverse))
    reps = order[np.r_[True, np.diff(inverse[order]) != 0]]
    tree = cKDTree(points[reps])
    ids, intended, predicted = proposals.T
    if len(reps) < 5:
        return np.zeros((len(ids), 7))
    out = []
    for start in range(0, len(ids), 4096):
        sl = slice(start, start + 4096)
        j = ids[sl]
        d, nn = tree.query(points[j], k=min(72, len(reps)), workers=1)
        near = reps[nn]
        colour = np.abs(rgb[near] - rgb[j, None]).mean(axis=2)
        match = (owners[near] == intended[sl, None]) & (
            words[near] == predicted[sl, None]
        )
        rival = (owners[near] > 0) & (owners[near] != intended[sl, None])
        base = np.exp(-((colour / 44.0) ** 2)) * (near != j[:, None])
        weights = []
        for scale in (0.05, 0.10, 0.20):
            w = base * (d < scale) * np.exp(-((d / scale) ** 2))
            weights.append((w * match).sum(1) / np.maximum(1e-8, w.sum(1)))
        agree = match & (d <= 0.10) & (colour <= 40)
        conflict = (rival & (d <= 0.075) & (colour <= 40)).sum(1)
        # A large normalized resultant signals support on only one side of an edge.
        directions = (points[near] - points[j, None]) / np.maximum(0.001, d[..., None])
        centre = np.linalg.norm(np.einsum("ijk,ij->ik", directions, agree), axis=1)
        count = agree.sum(1)
        # Locally coplanar contacts can look like a continuation of the object.
        xyz = points[near] - points[j, None]
        w = np.where(
            (d < 0.16) & (near != j[:, None]), np.exp(-((d / 0.105) ** 2)), 0.0
        )
        w /= np.maximum(w.sum(1, keepdims=True), 1e-8)
        delta = xyz - (w[..., None] * xyz).sum(1, keepdims=True)
        covariance = np.einsum("ijk,ijl,ij->ikl", delta, delta, w)
        rms = np.maximum(np.linalg.eigvalsh(covariance)[:, 0], 0.0) ** 0.5
        out.append(
            np.column_stack(
                [*weights, count, conflict, centre / np.maximum(count, 1), rms]
            )
        )
    return np.concatenate(out)


def propose(vertices, vocabulary, grid, masks, fresh):
    """Return sparse (index, existing owner, name) rows for a measured PLY prefix."""
    pairs = masks["pairs"]
    votes, seen = masks["votes"], masks["seen"]
    inverse = grid["inverse"]
    cells = grid["xyz"]
    words, owners = vertices["semantic_id"], vertices["instance_id"]
    if cells.shape != (len(cells), 3) or not np.isfinite(cells).all():
        raise ValueError("Expected finite 3D grid cell centres")
    if grid["plane"].shape != (len(cells),) or grid["plane"].dtype.kind != "b":
        raise ValueError("Invalid structural plane mask")
    if inverse.shape != (len(vertices),) or not np.issubdtype(
        inverse.dtype, np.integer
    ):
        raise ValueError("The grid must match the measured map prefix")
    if np.any((inverse < 0) | (inverse >= len(cells))):
        raise ValueError("Invalid grid index")
    if pairs.ndim != 2 or pairs.shape[1] != 3 or pairs.dtype.kind not in "iu":
        raise ValueError("Expected one index, owner and term per mask proposal")
    if (
        votes.dtype.kind not in "iu"
        or seen.dtype.kind not in "iu"
        or votes.shape != (len(pairs),)
        or seen.shape != votes.shape
        or np.any((votes <= 0) | (seen < votes))
    ):
        raise ValueError("Invalid camera group counts")
    if any(fresh[k].shape != (len(cells),) for k in ("term", "votes", "share")):
        raise ValueError("The second camera bank and measured grid disagree")
    j, oid, word = pairs.T
    if np.any((j < 0) | (j >= len(vertices))):
        raise ValueError("Invalid candidate vertex")
    background = [
        int(k)
        for k, name in vocabulary.items()
        if name.strip().casefold() in BACKGROUND
    ]
    allowed = (
        (owners[j] <= 0)
        & (oid > 0)
        & np.isin(words[j], background)
        & ~np.isin(word, background)
    )
    allowed &= np.isin(word, list(map(int, vocabulary)))
    if "grounded_name_id" in vertices.dtype.names:
        allowed &= vertices["grounded_name_id"][j] <= 0
    cell = inverse[j]
    corroborated = (
        (fresh["votes"][cell] > 0)
        & (fresh["share"][cell] >= 0.70)
        & (fresh["term"][cell] == word)
    )
    accept = allowed & (votes > seen // 2) & corroborated
    if not np.any(accept):
        return pairs[:0].copy()
    # Limit pressure from *all* raw proposals, even poorly supported ones.
    # High pressure can mean a thin foreground object is bleeding into the wall.
    existing, sizes = np.unique(owners, return_counts=True)
    proposed, pressure = np.unique(oid, return_counts=True)
    support = dict(zip(existing.tolist(), sizes.tolist()))
    safe = [
        owner
        for owner, num in zip(proposed, pressure)
        if num * 100 <= support.get(owner, 0)
    ]
    chosen = pairs[accept & ~grid["plane"][cell] & np.isin(oid, safe)]
    if not len(chosen):
        return pairs[:0].copy()
    fine, mid, wide, anchors, rivals, offset, rms = _surface_graph(
        vertices, inverse, cells, chosen
    ).T
    use = (
        (anchors >= 3)
        & (rivals == 0)
        & (wide >= 0.32)
        & (mid >= 0.36)
        & (offset < 0.8)
        & (fine >= 0.20)
        & (rms >= 0.010)
    )
    # Avoid extending either end of an object into its support or an adjacent wall.
    xyz = np.column_stack([vertices[k] for k in "xyz"])
    for owner in np.unique(chosen[use, 1]):
        where = use & (chosen[:, 1] == owner)
        p = xyz[owners == owner]
        axes = np.linalg.eigh(np.cov(p.T))[1]
        lo, hi = np.quantile(p @ axes, [0.03, 0.97], axis=0)
        cand = xyz[chosen[where, 0]] @ axes
        use[where] = ((cand >= lo) & (cand <= hi)).all(1)
    result = chosen[use]
    if len(result):
        # Conflicting hypotheses abstain. Retain the last occurrence of each open word.
        _, first, freq = np.unique(result[:, 0], return_index=True, return_counts=True)
        result = result[first[freq == 1]]
        values = words.copy()
        values[result[:, 0]] = result[:, 2]
        missing = np.setdiff1d(np.unique(words), np.unique(values))
        result = result[~np.isin(words[result[:, 0]], missing)]
    return result
