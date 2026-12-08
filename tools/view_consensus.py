"""Reconcile existing RGB-D map labels with independently located camera views.

Use native masks and paired free-text masks to locate objects already present
on measured surfaces of the map. Each frame casts at most one vote per vertex.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Lock, local

import cv2
import numpy as np
from complete_public_gaps import VOTE_SYNONYMS
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from split_observed_instances import matching_masks

NO_OBJECT = {
    "unknown",
    "unlabeled",
    "unlabelled",
    "otherfurniture",
    "floor",
    "wall",
    "ceiling",
}
UNNAMED = {"unknown", "unlabeled", "unlabelled", "otherfurniture"}
SMALL = np.ones((3, 3), dtype="uint8")


def norm(term):
    term = str(term).strip().lower()
    return VOTE_SYNONYMS.get(term, term)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def visible(points, pose, cam, depth, photo, colors, offset):
    """A row is usable only at a measured surface with compatible RGB."""
    pose = np.asarray(pose, dtype="f4")
    view = (points - pose[:3, 3]) @ pose[:3, :3]
    z = view[:, 2]
    inside = np.flatnonzero((z > 0.20) & (z < 6.0))
    h, w = depth.shape
    iz = 1 / z[inside]
    u = np.rint(view[inside, 0] * iz * cam.k[0, 0] + cam.k[0, 2]).astype("i4")
    v = np.rint(view[inside, 1] * iz * cam.k[1, 1] + cam.k[1, 2]).astype("i4")
    valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    j = inside[valid]
    pix = v[valid] * w + u[valid]
    agree = cam.color_valid.ravel()[pix] & (
        np.abs(depth.ravel()[pix] * 0.001 - z[j]) <= 0.025 + 0.004 * z[j]
    )
    j, pix = j[agree], pix[agree]
    delta = np.abs(colors[offset + j].astype("i2") - photo[pix].astype("i2")).sum(
        axis=1
    )
    good = delta <= 86
    return (j[good] + offset).astype("i4"), pix[good].astype("i4")


def owner_code(rows, pixels, labels, ids, terms, stride):
    """Use distinct camera pixels when selecting anchors, preventing dense geometry from casting extra votes."""
    keep = (ids[rows] > 0) & np.isin(labels[rows], terms)
    if np.count_nonzero(keep) < 12:
        return -1
    choices = ids[rows[keep]].astype("i8") * stride + labels[rows[keep]]
    # Distinct (pixel, owner) observations even where both map branches project.
    pair = np.unique(np.stack((pixels[keep], choices), axis=1), axis=0)
    names, count = np.unique(pair[:, 1], return_counts=True)
    k = count.argmax()
    if count[k] < max(12, 0.72 * count.sum(), 0.16 * np.unique(pixels).size):
        return -1
    return int(names[k])


def native_ballots(rows, pix, cam, receipt, mask_dir, lut, labels, ids, stride):
    path = mask_dir / "frames" / f"{receipt['frame_id']:06d}.npz"
    if digest(path) != receipt["mask_sha256"]:
        raise ValueError("Mismatched native camera mask")
    with np.load(path, allow_pickle=False) as archive:
        sem, score = cam.align_mask(archive["semantic"], archive["confidence"])
        local_ids, _ = cam.align_mask(archive["local_instance"], archive["confidence"])
    if sem.shape != cam.shape or np.max(sem) >= len(lut):
        raise ValueError("Unregistered mask or vocabulary")
    # Distance to the segmentation boundary in the registered camera image.
    local_ids = local_ids.astype("f4")
    inside = (
        (cv2.erode(local_ids, SMALL) == cv2.dilate(local_ids, SMALL))
        & (local_ids > 0)
        & (score >= 0.72)
    )
    at = np.flatnonzero(inside.ravel()[pix])
    vote = np.full(len(rows), -1, "i8")
    covered = np.zeros(len(rows), bool)
    if not len(at):
        return vote, covered
    word = lut[sem.ravel()[pix[at]].astype("i4")]
    group = local_ids.ravel()[pix[at]].astype("i8") * (stride + 1) + word + 1
    order = np.argsort(group, kind="stable")
    for g in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        ix, w = at[g], int(word[g[0]])
        if w < 0:
            continue
        covered[ix] = True
        tag = owner_code(rows[ix], pix[ix], labels, ids, (w,), stride)
        if tag >= 0:
            vote[ix] = tag
    return vote, covered


def geometry_agrees(xyz, rgb, current, indices, proposed):
    """Only nearby, similarly colored measured surfaces may support relabeling."""
    if not len(indices):
        return np.zeros(0, bool)
    tree = cKDTree(xyz)
    result = []
    for start in range(0, len(indices), 16000):
        j, p = indices[start : start + 16000], proposed[start : start + 16000]
        dist, near = tree.query(xyz[j], k=np.arange(1, min(40, len(xyz)) + 1))
        color = np.abs(rgb[near].astype("i2") - rgb[j, None].astype("i2")).mean(axis=2)
        weight = np.exp(-np.square(dist / 0.034) - np.square(color / 27))
        valid = (near != j[:, None]) & (dist <= 0.072) & (color <= 48)
        target = current[near] == p[:, None]
        origin = current[near] == current[j, None]
        yes = (weight * valid * target).sum(axis=1)
        no = (weight * valid * origin).sum(axis=1)
        # Explicit ties between touching original and proposed owners abstain.
        result.append(
            ((target & valid).sum(1) >= 3) & (yes >= 1.35 * no) & (yes >= 1.25)
        )
    return np.concatenate(result)


def infer(
    vertices,
    map_xyz,
    registered_xyz,
    branches,
    classes,
    native_classes,
    sensor,
    mask_dir,
    native_rows,
    open_rows,
    excluded_frames,
    workers=2,
):
    labels = vertices["semantic_id"].astype("i4")
    ids = vertices["instance_id"].astype("i4")
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    code = {norm(v): int(k) for k, v in classes.items()}
    stride = max(map(int, classes)) + 1
    current = ids.astype("i8") * stride + labels
    lut = np.full(max(map(int, native_classes)) + 1, -1, "i4")
    for k, name in native_classes.items():
        term = norm(name)
        if term not in NO_OBJECT:
            lut[int(k)] = code.get(term, -1)
    fixed_names = {norm(v) for v in native_classes.values()}
    open_codes = [
        int(k) for k, v in classes.items() if norm(v) not in fixed_names | UNNAMED
    ]
    apertures = [
        int(k)
        for k, v in classes.items()
        if norm(v) in {"door", "window", "curtain", "showercurtain"}
    ]
    byframe = {int(r["frame_id"]): r for r in native_rows}
    frames = sorted((set(byframe) | set(open_rows)) - set(excluded_frames))
    # Sensor streams seek independently, geometry and source labels are read-only.
    store = local()
    lock = Lock()
    centers = (
        np.stack(
            [
                np.stack([ps.get(f, np.eye(4))[:3, 3] for f in frames])
                for _, _, ps in branches
            ]
        )
        if frames
        else None
    )

    def ballot(item):
        ordinal, frame = item
        if not hasattr(store, "cam"):
            store.cam = AlignedSensor(sensor)
            with lock:
                close.callback(store.cam.close)
        cam = store.cam
        depth = cam.depth(frame)
        photo = cam.color(frame).reshape(-1, 3)
        seen, uv = [], []
        for lo, hi, poses in branches:
            if frame in poses and hi > lo:
                js, px = visible(
                    registered_xyz[lo:hi], poses[frame], cam, depth, photo, rgb, lo
                )
                seen.append(js)
                uv.append(px)
        if not seen:
            return ordinal, np.empty(0, "i4"), np.empty(0, "i4"), np.empty(0, "i4")
        j, pix = np.concatenate(seen), np.concatenate(uv)
        vote, seenmask = (
            native_ballots(
                j, pix, cam, byframe[frame], mask_dir, lut, labels, ids, stride
            )
            if frame in byframe
            else (np.full(len(j), -1, "i8"), np.zeros(len(j), bool))
        )
        # Overlapping prompts on the same image count once; incompatible owners veto the frame.
        for path, rec in open_rows.get(frame, ()):
            for terms, _, mask in matching_masks(path, rec, cam):
                available = {
                    code[norm(t)]
                    for t in terms
                    if norm(t) in code and norm(t) not in NO_OBJECT
                }
                if not available:
                    continue
                ix = np.flatnonzero(mask.ravel()[pix])
                if len(ix) < 12:
                    continue
                tag = owner_code(j[ix], pix[ix], labels, ids, tuple(available), stride)
                if tag < 0:
                    continue
                seenmask[ix] = True
                previous = vote[ix]
                good = (previous == -1) | (previous == tag)
                vote[ix] = np.where(good, tag, -2)
        different = (vote >= 0) & (current[j] != vote)
        return ordinal, j[seenmask], j[different], vote[different]

    total = np.zeros(len(vertices), "u2")
    candidate_rows, candidate_tags, times = [], [], []
    with ExitStack() as close, ThreadPoolExecutor(max_workers=workers) as executor:
        for ordinal, observed, rows, choices in executor.map(ballot, enumerate(frames)):
            total[observed] += 1
            if len(rows):
                candidate_rows.append(rows)
                candidate_tags.append(choices)
                times.append(np.full(len(rows), ordinal, "u2"))
    empty = (np.empty(0, "i4"), np.empty(0, "i8"))
    stats = {
        "frames": len(frames),
        "native_frames": len(set(frames) & set(byframe)),
        "open_frames": len(set(frames) & set(open_rows)),
        "view_workers": workers,
        "observed": int(np.count_nonzero(total)),
        "vote_events": int(sum(map(len, candidate_rows))),
    }
    if not candidate_rows:
        return empty, empty, stats
    rows = np.concatenate(candidate_rows)
    tags = np.concatenate(candidate_tags)
    frame = np.concatenate(times)
    # Keep the order of camera frames within each (vertex, owner, open label).
    # Using separate keys also supports sparse 32-bit instance identifiers.
    order = np.lexsort((tags, rows))
    rows, tags, frame = rows[order], tags[order], frame[order]
    start = np.r_[
        0, np.flatnonzero((rows[1:] != rows[:-1]) | (tags[1:] != tags[:-1])) + 1
    ]
    end = np.r_[start[1:] - 1, len(rows) - 1]
    n = end - start + 1
    rows, proposed = rows[start], tags[start]
    # A strict majority has at most one winner per vertex.
    majority = (n >= 2) & (n * 2 > total[rows])
    j, p, n, first, last = (
        rows[majority],
        proposed[majority],
        n[majority],
        frame[start[majority]],
        frame[end[majority]],
    )
    naive = (j, p)
    if not len(j):
        return naive, empty, stats
    side = np.searchsorted([x[1] for x in branches], j, side="right")
    span = np.linalg.norm(centers[side, first] - centers[side, last], axis=1)
    # Keep evidence for a physical child even if its parent table has more points.
    specific = np.isin(labels[j], open_codes) & (labels[j] != p % stride)
    aperture = np.isin(labels[j], apertures) & (labels[j] != p % stride)
    time_ids = np.asarray(frames)
    strong = (
        (n >= 3)
        & (n >= 0.8 * total[j])
        & (span >= 0.08)
        & (time_ids[last] - time_ids[first] >= 10)
    )
    strong &= ~specific & (~aperture | ((n >= 4) & (n == total[j])))
    a, b = j[strong], p[strong]
    local_ok = geometry_agrees(map_xyz, rgb, current, a, b)
    a, b = a[local_ok], b[local_ok]
    if len(a):
        # Do not use boundary evidence to erase a whole original object.
        old, count = np.unique(ids[a][ids[a] > 0], return_counts=True)
        owners, counts = np.unique(ids[ids > 0], return_counts=True)
        protect = old[count > 0.20 * counts[np.searchsorted(owners, old)]]
        keep = ~np.isin(ids[a], protect)
        a, b = a[keep], b[keep]
    stats.update(majority=len(j), view_supported=int(strong.sum()), strict=len(a))
    return naive, (a, b), stats
