"""Classify measured map vertices from registered SAM3 pixels across physical viewpoints."""

from pathlib import Path
import numpy as np

from natural_semantics import normalized
from observed_color_guard import coordinates, rgb
from retain_witnessed_doors import estimated_poses


def observed_pixels(points, pose, camera, depth):
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    z = p[:, 2]
    u = np.rint(camera.k[0, 0] * p[:, 0] / np.maximum(z, 0.15) + camera.k[0, 2]).astype(
        "i4"
    )
    v = np.rint(camera.k[1, 1] * p[:, 1] / np.maximum(z, 0.15) + camera.k[1, 2]).astype(
        "i4"
    )
    h, w = camera.shape
    i = np.flatnonzero(
        (z > 0.20) & (z < 6.0) & (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1)
    )
    pixel = v[i] * w + u[i]
    measured = depth.ravel()[pixel] * 0.001
    good = np.abs(measured - z[i]) <= 0.04 + 0.008 * z[i]
    return i[good], pixel[good]


def accumulate(
    native,
    final,
    camera,
    rows,
    mask_dir,
    trajectory,
    primary,
    secondary,
    classes,
    digest,
):
    n = len(native)
    count = max(map(int, classes)) + 1
    totals = np.zeros((len(final), count), "u2")
    photo = np.zeros_like(totals)
    aperture_rays = np.zeros(len(final), "u2")
    window = next(
        (int(k) for k, v in classes.items() if normalized(v) == "window"), None
    )
    # Each vertex is queried in the coordinate frame of its own acquisition branch.
    # Original primary identity permits native XYZ + native pose when the deformation
    # trajectory is unavailable. No camera is substituted for a secondary surface.
    streams = [
        (
            0,
            coordinates(final[:n] if primary else native),
            estimated_poses(primary or trajectory)[0],
        )
    ]
    if secondary and n < len(final):
        streams.append((n, coordinates(final[n:]), estimated_poses(secondary)[0]))
    streams = [(k, x.astype("f4"), p) for k, x, p in streams]
    colors = rgb(final).astype("i2")
    h, w = camera.shape
    previous = -100
    for row in rows:
        frame = int(row["frame_id"])
        if frame - previous < 5:
            continue
        previous = frame
        f = Path(mask_dir) / "frames" / f"{frame:06d}.npz"
        if digest(f) != row["mask_sha256"]:
            raise ValueError(f"SAM3 evidence changed in frame {frame}")
        with np.load(f, allow_pickle=False) as z:
            sem = z["semantic"]
            confidence = z["confidence"]
        if (
            sem.shape != (h, w)
            or confidence.shape != sem.shape
            or sem.min() < 0
            or sem.max() >= count
        ):
            raise ValueError(
                "Expected native semantic IDs on the registered depth grid"
            )
        trusted = np.zeros((h, w), bool)
        center = sem[1:-1, 1:-1]
        trusted[1:-1, 1:-1] = (
            (center != 0)
            & (center == sem[:-2, 1:-1])
            & (center == sem[2:, 1:-1])
            & (center == sem[1:-1, :-2])
            & (center == sem[1:-1, 2:])
            & (confidence[1:-1, 1:-1] >= 0.70)
        )
        depth = camera.depth(frame)
        image = camera.color(frame).reshape(-1, 3)
        for offset, points, poses in streams:
            if frame not in poses:
                continue
            pose = poses[frame].astype("f4")
            for start in range(0, len(points), 180000):
                chunk = points[start : start + 180000]
                ix, pix = observed_pixels(chunk, pose, camera, depth)
                ok = trusted.ravel()[pix]
                ix = ix[ok] + offset + start
                pix = pix[ok]
                label = sem.ravel()[pix]
                totals[ix, label] += 1
                compatible = np.abs(image[pix] - colors[ix]).mean(axis=1) <= 30
                photo[ix[compatible], label[compatible]] += 1
                if window is not None and np.any((sem == window) & trusted):
                    # Glass can have no depth return or a return from behind the pane.
                    # Such rays flag potentially ambiguous surface identity; they never
                    # provide positive 3D window labels on their own.
                    p = (chunk - pose[:3, 3]) @ pose[:3, :3]
                    z = p[:, 2]
                    u = np.rint(
                        camera.k[0, 0] * p[:, 0] / np.maximum(z, 0.15) + camera.k[0, 2]
                    ).astype("i4")
                    v = np.rint(
                        camera.k[1, 1] * p[:, 1] / np.maximum(z, 0.15) + camera.k[1, 2]
                    ).astype("i4")
                    j = np.flatnonzero(
                        (z > 0.20)
                        & (z < 6)
                        & (u >= 1)
                        & (u < w - 1)
                        & (v >= 1)
                        & (v < h - 1)
                    )
                    yy, xx = v[j], u[j]
                    dep = depth[yy, xx] * 0.001
                    glass = (sem[yy, xx] == window) & trusted[yy, xx]
                    touches = (dep == 0) | (np.abs(z[j] - dep) <= 0.10 + 0.015 * z[j])
                    aperture_rays[offset + start + j[glass & touches]] += 1
    return totals, photo, aperture_rays


def reconcile(
    totals,
    photo,
    aperture_rays,
    native_codes,
    base,
    instances,
    visible,
    table,
    native_classes,
    closed_classes,
):
    """Preserve measured foreground and resolve structural conflicts at the same 3D vertices."""
    names = {normalized(v): int(k) for k, v in native_classes.items()}
    closed = {normalized(v): int(k) for k, v in closed_classes.items()}
    aperture = [
        names[x] for x in ("window", "door", "curtain", "showercurtain") if x in names
    ]
    broad = [
        closed[x]
        for x in ("unknown", "unlabeled", "wall", "floor", "otherfurniture")
        if x in closed
    ]
    background = [
        names[x]
        for x in ("unknown", "unlabeled", "wall", "floor", "otherfurniture")
        if x in names
    ]
    fixed = [closed[x] for x in ("door", "curtain", "showercurtain") if x in closed]
    repaired = visible.copy()
    index = np.arange(len(base))
    best = totals.argmax(axis=1)
    support = totals[index, best].astype("i4")
    total = totals.sum(axis=1, dtype="i4")
    color = photo[index, best]
    winner = table[best]
    agree = best == native_codes
    strong = (support >= 3) & (color >= 2) & (4 * support >= 3 * total)
    concrete = (support >= 4) & (5 * support >= 4 * total)
    specific = ~np.isin(best, background)
    open_class = ~np.isin(winner, list(map(int, closed_classes)))
    allow = strong & (np.isin(base, broad) | agree | concrete) & (specific | agree)
    # A room-door or curtain label has high priority only on its observed surface.
    # A closed prediction can span an entire neighboring wall. Withdraw its label
    # where the tracked surface and multiple registered pixel interiors agree on
    # a different class and no reliable view confirms the protected class there.
    protected = np.isin(base, fixed)
    protected_observations = np.zeros(len(base), dtype="u2")
    for category in ("door", "curtain", "showercurtain"):
        if category in names and category in closed:
            ix = base == closed[category]
            protected_observations[ix] = totals[ix, names[category]]
    rebuttal = agree & (support >= 4) & (color >= 2) & (support * 5 >= 4 * total)
    allow &= ~protected | (rebuttal & (protected_observations == 0))
    # The upstream room-door policy verifies the door leaf and instance. A cabinet
    # door inside a SAM door mask cannot allocate another room-door instance here.
    if "door" in names:
        allow &= best != names["door"]
    # Glass, curtains and doors can share depth pixels with the objects seen through
    # or beyond them. A competing aperture observation vetoes a global object repaint.
    aperture_votes = (
        totals[:, aperture].max(axis=1) if aperture else np.zeros(len(base), "u2")
    )
    ambiguous = (aperture_votes > 0) | (aperture_rays >= 2)
    contested = ambiguous & ~np.isin(visible, list(map(int, closed_classes)))
    repaired[contested] = base[contested]
    allow &= ~(open_class & ambiguous)
    repaired[allow] = winner[allow]
    # A repeatedly observed window may have weak photometric agreement through glass.
    # Keep it when it dominates the semantic observations; do not erase a protected door.
    if "window" in names:
        window = names["window"]
        aperture_wins = (
            (best == window)
            & (support >= 2)
            & (support * 3 >= 2 * total)
            & ~np.isin(base, fixed)
        )
        repaired[aperture_wins] = table[window]
    # Check the instance as well as the individual pixels. A large predicted door
    # can consist almost entirely of an originally tracked wall, with no observed
    # door surface. Keep all locally confirmed door/curtain points intact.
    for category in ("door", "curtain", "showercurtain"):
        if category not in names or category not in closed:
            continue
        for oid in np.unique(instances[base == closed[category]]):
            if oid <= 0:
                continue
            site = np.flatnonzero((instances == oid) & (base == closed[category]))
            known = native_codes[site] > 0
            if (
                known.sum() < 30
                or np.mean(native_codes[site][known] == names[category]) > 0.03
            ):
                continue
            for back_name in ("wall", "floor"):
                if back_name not in names:
                    continue
                code = names[back_name]
                original = native_codes[site] == code
                evidence = totals[site, code].astype("i4")
                corroborated = original & (evidence >= 2) & (total[site] == evidence)
                if original.sum() < 0.85 * known.sum() or corroborated.sum() < max(
                    20, 0.10 * known.sum()
                ):
                    continue
                measured = original & (evidence >= 1) & (total[site] == evidence)
                repaired[site[measured]] = table[code]
    return repaired
