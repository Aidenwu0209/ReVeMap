"""Complete a missing object interior using the same observed mask as its measured neighbors."""

from collections import Counter
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from guard_scene_objects import check_scene_objects
from lift_scene_objects import (
    BASELINE_M,
    BROAD,
    MIN_SCORE,
    NON_OBJECTS,
    projected,
    protected,
)
from natural_semantics import normalized
from observed_color_guard import coordinates, rgb
from overlapping_names import KEYS
from render_observed_camera import AlignedSensor, digest, read
from retain_witnessed_doors import estimated_poses


def family(name):
    term = normalized(name)
    return KEYS.get(term, term)


def empty_source_points(indices, native, semantic, instance, classes, native_classes):
    """Select measured native vertices that were unnamed and uninstanced in both maps."""
    unknown = {"unknown", "unlabeled"}
    current = [int(k) for k, v in classes.items() if normalized(v) in unknown]
    original = [int(k) for k, v in native_classes.items() if normalized(v) in unknown]
    keep = (
        (indices < len(native))
        & np.isin(semantic[indices], current)
        & (instance[indices] <= 0)
    )
    prefix = indices[keep]
    keep[keep] = np.isin(native["semantic_id"][prefix], original) & (
        native["instance_id"][prefix] <= 0
    )
    return keep


def neighbor_proposals(
    native, base, semantic, instance, classes, native_classes, terms
):
    """Find unlabeled or generic points bounded by two measured seeds of the same physical object."""
    labels = {int(k): family(v) for k, v in classes.items()}
    native_names = {int(k): family(v) for k, v in native_classes.items()}
    valid = {
        code
        for code, term in labels.items()
        if term in terms and term not in BROAD | NON_OBJECTS and not protected(term)
    }
    anchor = np.flatnonzero(np.isin(semantic, list(valid)) & (instance > 0))
    empty = np.empty(0, "i4")
    if len(anchor) < 2:
        return empty, np.empty((0, 2), "i4")
    # Specific established labels retain ownership. A structural surface can only
    # be reassigned to the specific name originally recorded at this same vertex.
    soft = np.isin(
        semantic,
        [
            c
            for c, t in labels.items()
            if t in {"unknown", "unlabeled", "otherfurniture"}
        ],
    )
    orig = native["semantic_id"]
    protected_prior = np.array(
        [protected(native_names.get(i, "")) for i in range(max(native_names) + 1)]
    )
    broad = np.isin(
        semantic[: len(native)], [c for c, t in labels.items() if t in BROAD]
    )
    specific = np.isin(
        orig,
        [
            c
            for c, t in native_names.items()
            if t in terms and t not in BROAD | NON_OBJECTS and not protected(t)
        ],
    )
    maybe = soft.copy()
    maybe[: len(native)] |= broad & specific
    maybe[: len(native)] &= ~protected_prior[orig]
    q = np.flatnonzero(maybe)
    if not len(q):
        return empty, np.empty((0, 2), "i4")
    xyz = coordinates(base)
    dist, near = cKDTree(xyz[anchor]).query(xyz[q], k=2, distance_upper_bound=0.06)
    close = np.isfinite(dist[:, 1])
    q, near = q[close], anchor[near[close]]
    first, second = near.T
    color = rgb(base).astype("i2")
    same = (semantic[first] == semantic[second]) & (instance[first] == instance[second])
    same &= (np.abs(color[q, None] - color[near]).mean(axis=2) <= 24).all(axis=1)
    for code in np.unique(semantic[first]):
        native_support = np.zeros(len(q), bool)
        pre = q < len(orig)
        native_support[pre] = np.isin(
            orig[q[pre]],
            [k for k, term in native_names.items() if term == labels[int(code)]],
        )
        same &= (semantic[first] != code) | soft[q] | native_support
    return q[same], near[same]


def mask_owners(path, row, camera, active):
    """Keep the identity of each individual source mask and independent aperture evidence."""
    if digest(path) != row["sha256"]:
        raise ValueError("Changed discovery masks")
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(z["shape"])
        names, scores, packed = (z[k] for k in ("terms", "scores", "masks"))
    if (
        shape != camera.color_shape
        or len(names) != row["count"]
        or len(names) != len(packed)
    ):
        raise ValueError("Discovery resolution or instance count differs")
    h, w = camera.shape
    masks = {}
    apertures = np.zeros((h, w), bool)
    kernel = np.ones((3, 3), "u1")
    for i, (word, score) in enumerate(zip(names, scores)):
        term = family(str(word))
        aperture = protected(str(word))
        if score < MIN_SCORE or (term not in active and not aperture):
            continue
        mask = np.unpackbits(packed[i], count=shape[0] * shape[1]).reshape(shape)
        if not camera.aligned:
            mask = cv2.remap(mask, camera.mx, camera.my, cv2.INTER_NEAREST)
        if aperture:
            apertures |= mask.astype(bool)
        elif term in active:
            inside = cv2.erode(
                mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
            ).astype(bool)
            masks.setdefault(term, []).append(inside.ravel())
    return masks, apertures.ravel()


def depth_interiors(depth):
    """Require valid four-neighbor measured depth on the same local surface."""
    f = depth.astype("f4")
    result = np.zeros(depth.shape, bool)
    m = f[1:-1, 1:-1]
    neighbors = [f[:-2, 1:-1], f[2:, 1:-1], f[1:-1, :-2], f[1:-1, 2:]]
    result[1:-1, 1:-1] = (m > 0) & np.logical_and.reduce(
        [(v > 0) & (np.abs(v - m) <= 40 + 0.008 * m) for v in neighbors]
    )
    return result.ravel()


def complete(
    native,
    base,
    semantic,
    instance,
    classes,
    native_classes,
    *,
    sensor,
    native_trajectory,
    discovery_dir,
    primary_trajectory=None,
    secondary_trajectory=None,
    source_index=None,
    mask_dir=None,
    policy="observed",
):
    discovery_dir = Path(discovery_dir)
    ledger = read(discovery_dir / "detections.json")
    cap = discovery_dir / "captions.json"
    if digest(cap) != ledger["caption_sha256"]:
        raise ValueError("Discovery captions changed")
    counts = Counter(
        t for row in read(cap)["samples"] for t in {family(v) for v in row["terms"]}
    )
    valid = {family(t) for t in ledger["terms"] if counts[family(t)] >= 2}
    q, anchor = neighbor_proposals(
        native, base, semantic, instance, classes, native_classes, valid
    )
    if policy == "empty-only":
        keep = empty_source_points(
            q, native, semantic, instance, classes, native_classes
        )
        q, anchor = q[keep], anchor[keep]
    elif policy != "observed":
        raise ValueError(f"Unknown object interior policy: {policy}")
    out = {
        k: np.zeros(0, "i4") for k in ("index", "label_id", "instance_id", "object_id")
    }
    stats = dict(
        policy=policy,
        geometric_candidates=len(q),
        two_view_same_mask=0,
        accepted_points=0,
        new_instance_ids=0,
    )
    if not len(q):
        return out, stats
    classes = {int(k): v for k, v in classes.items()}
    label = semantic[anchor[:, 0]]
    term_codes = {family(classes[int(c)]) for c in np.unique(label)}
    groups = {
        t: np.flatnonzero(
            np.isin(label, [c for c, v in classes.items() if family(v) == t])
        )
        for t in term_codes
    }
    selected, inv = np.unique(np.column_stack((q, anchor)).ravel(), return_inverse=True)
    # Every candidate and each seed must be seen in the same physical camera at the
    # registered depth. Independent pose tracks use their own camera-coordinate arrays.
    flat = inv.reshape(-1, 3)
    prefix = int(np.searchsorted(selected, len(native)))
    colors = rgb(base[selected]).astype("i2")
    geom = [
        (
            0,
            coordinates(
                base[selected[:prefix]]
                if primary_trajectory
                else native[selected[:prefix]]
            ),
            estimated_poses(primary_trajectory or native_trajectory)[0],
        )
    ]
    if secondary_trajectory:
        geom.append(
            (
                prefix,
                coordinates(base[selected[prefix:]]),
                estimated_poses(secondary_trajectory)[0],
            )
        )
    counters = np.zeros((2, len(q)), "i4")
    prior = np.zeros((len(q), 3), "f4")
    separated = np.zeros(len(q), bool)
    aperture = np.zeros(len(q), bool)
    known = (
        {int(r["frame_id"]): r["color_sha256"] for r in read(source_index)}
        if source_index
        else {}
    )
    with closing(AlignedSensor(sensor)) as camera:
        for row in ledger["frames"]:
            fid = int(row["frame_id"])
            if fid not in known:
                import hashlib

                offset, size = camera.color_offsets[fid]
                camera.stream.seek(offset)
                observed_hash = hashlib.sha256(camera.stream.read(size)).hexdigest()
            else:
                observed_hash = known[fid]
            if observed_hash != row["rgb_sha256"]:
                raise ValueError("Discovery photo and measured color source differ")
            active = term_codes & {family(t) for t in row["queried_terms"]}
            if not active:
                continue
            masks, glass = mask_owners(discovery_dir / row["file"], row, camera, active)
            depth = camera.depth(fid)
            surface = depth_interiors(depth)
            photo = camera.color(fid).reshape(-1, 3).astype("i2")
            pix = np.full(len(selected), -1, "i4")
            centers = np.zeros((len(geom), 3), "f4")
            for branch, (start, x, poses) in enumerate(geom):
                if fid not in poses or not len(x):
                    continue
                centers[branch] = poses[fid][:3, 3]
                loc, uv = projected(x, poses[fid], camera, depth, photo, colors, start)
                pix[loc] = uv
            for name in active:
                ids = groups[name]
                px = pix[flat[ids]]
                seen = px[:, 0] >= 0
                aperture[ids[seen]] |= glass[px[seen, 0]]
                seen &= surface[px[:, 0]]
                counters[0, ids[seen]] += 1
                valid_pixels = seen & (px >= 0).all(axis=1)
                ids = ids[valid_pixels]
                px = px[valid_pixels]
                hit = np.zeros(len(ids), bool)
                for mask in masks.get(name, []):
                    hit |= mask[px].all(axis=1)
                ids = ids[hit]
                if not len(ids):
                    continue
                branch = (flat[ids, 0] >= prefix).astype("i4")
                center = centers[branch]
                first = counters[1, ids] == 0
                prior[ids[first]] = center[first]
                separated[ids] |= (
                    np.linalg.norm(prior[ids] - center, axis=1) >= BASELINE_M
                )
                counters[1, ids] += 1
    use = (counters[1] >= 2) & (2 * counters[1] > counters[0]) & separated & ~aperture
    out = dict(
        index=q[use].astype("i4"),
        label_id=label[use].astype("i4"),
        instance_id=instance[anchor[use, 0]].astype("i4"),
        object_id=np.zeros(int(use.sum()), "i4"),
    )
    stats["two_view_same_mask"] = len(out["index"])
    out, visibility = check_scene_objects(
        native,
        base,
        semantic,
        classes,
        out,
        native_classes,
        mask_dir,
        source_index,
        sensor,
        native_trajectory,
        primary_trajectory,
        secondary_trajectory,
    )
    stats.update(accepted_points=len(out["index"]), native_visibility=visibility)
    return out, stats
