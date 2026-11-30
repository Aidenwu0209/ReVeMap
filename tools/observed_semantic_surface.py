"""Carry native object surfaces through refinement and check their labels on RGB-D pixels."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from natural_semantics import normalized
from observed_color_guard import Sensor, coordinates, rgb
from retain_witnessed_doors import estimated_poses


BACKGROUND = {"wall", "floor", "unknown", "unlabeled", "otherfurniture"}
PROTECTED = {"door", "curtain", "showercurtain"}


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def label_space(native_classes, closed_classes):
    classes = {int(k): v for k, v in closed_classes.items()}
    ids = {normalized(v): k for k, v in classes.items()}
    translate = np.zeros(max(map(int, native_classes)) + 1, "i4")
    for k, name in sorted(native_classes.items(), key=lambda kv: int(kv[0])):
        label = normalized(name)
        if label not in ids:
            ids[label] = max(classes) + 1
            classes[ids[label]] = name
        translate[int(k)] = ids[label]
    return classes, translate


def source_rows(native, final):
    """The mesher preserves the primary vertex ordering; added samples have no such identity."""
    n = len(native)
    if n > len(final) or not np.array_equal(rgb(native), rgb(final[:n])):
        raise ValueError(
            "Refinement primary vertices do not match the native RGB lineage"
        )
    rows = np.full(len(final), -1, "i4")
    rows[:n] = np.arange(n, dtype="i4")
    if not n or n == len(final):
        return rows
    xyz, colors = coordinates(final), rgb(final).astype("i2")
    tree = cKDTree(xyz[:n])
    for lo in range(n, len(final), 100000):
        hi = min(lo + 100000, len(final))
        dist, pair = tree.query(xyz[lo:hi], k=2, distance_upper_bound=0.045)
        ix = np.flatnonzero(np.isfinite(dist[:, 1]))
        a, b = pair[ix].T
        ok = (
            (native["semantic_id"][a] == native["semantic_id"][b])
            & (native["instance_id"][a] == native["instance_id"][b])
            & (np.abs(colors[a] - colors[lo + ix]).max(axis=1) <= 32)
        )
        rows[lo + ix[ok]] = a[ok]
    return rows


def mask_rows(mask_dir, native_index):
    records = read(mask_dir / "FRAMES.json")
    if not records:
        raise ValueError("Empty SAM3 mask index")
    reference = {int(r["frame_id"]): r for r in read(native_index)}
    seen = set()
    for row in records:
        fid = int(row["frame_id"])
        if fid in seen or fid not in reference:
            raise ValueError("Mask frame IDs do not match the native observation index")
        seen.add(fid)
        if any(row[k] != reference[fid][k] for k in ("color_sha256", "depth_sha256")):
            raise ValueError(f"Mask inputs differ from the recorded RGB-D frame {fid}")
        if row["mask_sha256"] != reference[fid]["mask_sha256"]:
            raise ValueError(
                f"Mask output differs from the native observation in frame {fid}"
            )
    return sorted(records, key=lambda r: r["frame_id"])


def sample_evidence(
    points, colors, poses, camera, rows, mask_dir, expected, background
):
    """A frame can confirm a category, contradict it, or provide no measurement."""
    pos = np.zeros(len(points), "i2")
    neg = np.zeros_like(pos)
    first = np.full(len(points), np.iinfo("i4").max, "i4")
    last = np.full(len(points), -1, "i4")
    competing_object = np.zeros_like(pos)
    color_hits = np.zeros_like(pos)
    conflicting_view = np.zeros_like(pos)
    w = camera.shape[1]
    for row in rows:
        fid = int(row["frame_id"])
        if fid not in poses:
            continue
        pose = poses[fid]
        xyz = (points - pose[:3, 3]) @ pose[:3, :3]
        z = xyz[:, 2]
        u = np.rint(
            camera.k[0, 0] * xyz[:, 0] / np.maximum(z, 0.15) + camera.k[0, 2]
        ).astype("i4")
        v = np.rint(
            camera.k[1, 1] * xyz[:, 1] / np.maximum(z, 0.15) + camera.k[1, 2]
        ).astype("i4")
        idx = np.flatnonzero(
            (z > 0.20)
            & (z < 6.0)
            & (u >= 1)
            & (u < w - 1)
            & (v >= 1)
            & (v < camera.shape[0] - 1)
        )
        if not len(idx):
            continue
        dep = camera.depth(fid)
        measured = dep[v[idx], u[idx]] * 0.001
        idx = idx[np.abs(measured - z[idx]) <= 0.04 + 0.008 * z[idx]]
        if not len(idx):
            continue
        file = mask_dir / "frames" / f"{fid:06d}.npz"
        if digest(file) != row["mask_sha256"]:
            raise ValueError(f"SAM3 mask digest mismatch for frame {fid}")
        with np.load(file, allow_pickle=False) as f:
            sem = f["semantic"]
            conf = f["confidence"]
            if sem.shape != camera.shape or conf.shape != sem.shape:
                raise ValueError(
                    "SAM3 masks and registered depth must share a pixel grid"
                )
            flat = sem.ravel()
            pixel = v[idx] * w + u[idx]
            code = flat[pixel]
            interior = (
                (code == flat[pixel - 1])
                & (code == flat[pixel + 1])
                & (code == flat[pixel - w])
                & (code == flat[pixel + w])
            )
            valid = interior & (conf.ravel()[pixel] >= 0.55) & (code > 0)
        agrees = code == expected[idx]
        hit = idx[valid & agrees]
        miss = idx[valid & (code != expected[idx])]
        pos[hit] += 1
        neg[miss] += 1
        first[hit] = np.minimum(first[hit], fid)
        last[hit] = fid
        observed = camera.color(fid)[v[idx], u[idx]].astype("i2")
        residual = np.abs(observed - colors[idx]).mean(axis=1)
        color_hits[idx[valid & agrees & (residual <= 30)]] += 1
        competitor = (
            valid & ~agrees & ~np.isin(code, background) & (conf.ravel()[pixel] >= 0.75)
        )
        competing_object[idx[competitor]] += 1
        conflicting_view[idx[competitor & (residual > 30)]] += 1
    return (
        pos,
        neg,
        (last.astype("i8") - first >= 5),
        color_hits,
        competing_object,
        conflicting_view,
    )


def adjacent_objects(native, final, src, table, closed_classes):
    """Offer nearby tracked foreground as a hypothesis for previously unnamed samples."""
    n = len(native)
    external = ~np.isin(table[native["semantic_id"]], list(map(int, closed_classes)))
    anchors = np.flatnonzero(
        external & (native["instance_id"] > 0) & (native["confidence"] >= 0.7)
    )
    extended = np.zeros(len(final), bool)
    if len(anchors) < 2:
        return extended
    xyz, colors = coordinates(final), rgb(final).astype("i2")
    tree = cKDTree(xyz[anchors])
    wanted = np.flatnonzero((src < 0) | ~external[np.maximum(src, 0)])
    for start in range(0, len(wanted), 100000):
        targets = wanted[start : start + 100000]
        dist, nn = tree.query(xyz[targets], k=2, distance_upper_bound=0.06)
        keep = np.flatnonzero(np.isfinite(dist[:, 1]))
        a, b = anchors[nn[keep]].T
        j = targets[keep]
        match = (
            (native["semantic_id"][a] == native["semantic_id"][b])
            & (native["instance_id"][a] == native["instance_id"][b])
            & (np.abs(colors[a] - colors[j]).mean(axis=1) <= 24)
        )
        # Preserve an existing specific foreground hypothesis from the tracked map.
        original = src[j]
        eligible = (original < 0) | (
            native["instance_id"][np.maximum(original, 0)] <= 0
        )
        match &= eligible
        src[j[match]] = a[match]
        extended[j[match]] = True
    return extended


def instance_assignments(native, final, src, ix, label, table):
    original = native["instance_id"]
    source = src[ix]
    matched = (source >= 0) & (
        table[native["semantic_id"][np.maximum(source, 0)]] == label
    )
    owner = np.where(matched, original[np.maximum(source, 0)], 0).astype("i4")
    result = np.zeros(len(ix), "i4")
    next_id = int(final["instance_id"].max(initial=0))
    native_visible = table[native["semantic_id"]]
    n = len(native)
    # A native instance can contain several semantic classes. Only same-class anchors vote.
    for oid, code in np.unique(np.column_stack([owner, label]), axis=0):
        if oid <= 0:
            continue
        matches = (
            (original == oid)
            & (native_visible == code)
            & (final["semantic_id"][:n] == code)
        )
        anchor = final["instance_id"][:n][matches]
        anchors, counts = np.unique(anchor[anchor > 0], return_counts=True)
        if len(anchors) and counts.max() >= max(8, 0.65 * counts.sum()):
            ident = anchors[counts.argmax()]
        else:
            next_id += 1
            if next_id > np.iinfo("i4").max:
                raise ValueError("No free display instance ID")
            ident = next_id
        result[(owner == oid) & (label == code)] = ident
    return owner, result


def repair(
    native,
    final,
    native_classes,
    closed_classes,
    *,
    sensor,
    trajectory,
    mask_dir=None,
    native_index=None,
    primary_trajectory=None,
    secondary_trajectory=None,
):
    classes, table = label_space(native_classes, closed_classes)
    src = source_rows(native, final)
    extended = (
        adjacent_objects(native, final, src, table, closed_classes)
        if mask_dir is not None
        else np.zeros(len(final), bool)
    )
    raw = native["semantic_id"][np.maximum(src, 0)]
    label = table[raw]
    base = final["semantic_id"]
    ncodes = {normalized(name): int(i) for i, name in native_classes.items()}
    shared = set(map(int, closed_classes))
    excluded = [
        i for i, n in classes.items() if normalized(n) in BACKGROUND | PROTECTED
    ]
    protected = [i for i, n in classes.items() if normalized(n) in PROTECTED]
    back = [i for i, n in classes.items() if normalized(n) in BACKGROUND]
    open_label = ~np.isin(label, list(shared))
    candidate = (
        (src >= 0)
        & (base != label)
        & ~np.isin(label, excluded)
        & ~np.isin(base, protected)
        & (open_label | np.isin(base, back))
    )
    ix = np.flatnonzero(candidate)
    owners = native["instance_id"][src[ix]]
    conf = native["confidence"][src[ix]]
    # Preserve the actual tracked foreground when the 20-class expert cannot name it.
    # A high-confidence native surface can survive a missing saved camera observation.
    prior = open_label[ix] & (owners > 0) & (conf >= 0.70) & ~extended[ix]
    accept = prior.copy()
    stats = dict(candidates=len(ix), native_prefix=len(native), mask_frames=0)
    visible = base.copy()
    if mask_dir is not None:
        if native_index is None:
            raise ValueError("Need the source RGB-D observation index for pixel masks")
        mask_dir = Path(mask_dir)
        rows = mask_rows(mask_dir, native_index)
        stats["mask_frames"] = len(rows)
        cam = Sensor(sensor)
        try:
            main = ix < len(native)
            for mask, refined_pose in (
                (main, primary_trajectory),
                (~main, secondary_trajectory),
            ):
                loc = np.flatnonzero(mask)
                if not len(loc):
                    continue
                if refined_pose is None:
                    # The tracked native vertex and native pose are a matched pair.
                    # For a new point this can audit its source, not its new location.
                    loc = loc[ix[loc] < len(native)]
                    # Source-space rays verify only actual primary samples.
                    # A nearby object's point must not stand in for the target vertex.
                    points = coordinates(native[ix[loc]])
                    pose_file = trajectory
                else:
                    points = coordinates(final[ix[loc]])
                    pose_file = refined_pose
                if len(loc):
                    poses, _ = estimated_poses(pose_file)
                    pos, neg, spaced, photo, other, unstable = sample_evidence(
                        points,
                        rgb(final[ix[loc]]).astype("i2"),
                        poses,
                        cam,
                        rows,
                        mask_dir,
                        raw[ix[loc]],
                        [ncodes[k] for k in BACKGROUND if k in ncodes],
                    )
                    repeated = (pos >= 2) & spaced & (pos >= 2 * neg) & (photo >= 1)
                    contradicted = (
                        ((neg >= 2) & (neg >= pos)) | (other >= 2) | (unstable >= 1)
                    )
                    existing = prior[loc] & ((pos >= 1) | np.isin(base[ix[loc]], back))
                    accept[loc] = (existing | repeated) & ~contradicted
                    stats["pixel_confirmed"] = stats.get("pixel_confirmed", 0) + int(
                        repeated.sum()
                    )
                    stats["vetoed_prior"] = stats.get("vetoed_prior", 0) + int(
                        (prior[loc] & contradicted).sum()
                    )
            from multiview_surface_labels import accumulate, reconcile

            visible[ix[accept]] = label[ix[accept]]
            total, photo, aperture_rays = accumulate(
                native,
                final,
                cam,
                rows,
                mask_dir,
                trajectory,
                primary_trajectory,
                secondary_trajectory,
                native_classes,
                digest,
            )
            visible = reconcile(
                total,
                photo,
                aperture_rays,
                np.where(src >= 0, raw, -1),
                base,
                final["instance_id"],
                visible,
                table,
                native_classes,
                closed_classes,
            )
        finally:
            cam.close()
    else:
        visible[ix[accept]] = label[ix[accept]]
    chosen = np.flatnonzero(visible != base)
    source_id, display_id = instance_assignments(
        native, final, src, chosen, visible[chosen], table
    )
    stats["changed"] = len(chosen)
    return (
        dict(
            index=chosen.astype("i4"),
            label_id=visible[chosen],
            object_id=source_id,
            instance_id=display_id,
        ),
        classes,
        stats,
    )
