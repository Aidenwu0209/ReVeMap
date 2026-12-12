"""Join duplicate physical object IDs using aligned native masks and measured surfaces."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from consensus_instance_review import PROTECTED
from heavy_rgbd_camera import view_groups
from scipy.spatial import cKDTree
from view_consensus import norm, visible


def _frame_counts(rows):
    """One vote per camera pixel, word, source and current owner."""
    if not len(rows):
        return []
    ordered = rows[np.lexsort(rows.T[::-1])]
    changes = ordered[1:] != ordered[:-1]
    distinct_pixels = np.r_[True, changes.any(1)]
    starts = np.r_[0, np.flatnonzero(changes[:, :-1].any(1)) + 1]
    counts = np.add.reduceat(distinct_pixels.astype(np.int32), starts)
    return [
        (*map(int, ordered[k, :4]), int(n)) for k, n in zip(starts, counts) if n >= 2
    ]


def _aligned_masks(camera, data, shape):
    files = ["semantic", "local_instance", "confidence"]
    if any(data[k].shape != shape for k in files):
        raise ValueError("Native masks must match the depth raster dimensions")
    mask, confidence = camera.align_mask(data["local_instance"], data["confidence"])
    semantic, _ = camera.align_mask(data["semantic"], data["confidence"])
    return mask.ravel(), semantic.ravel(), confidence.ravel()


def capture_counts(
    vertices,
    sources,
    classes,
    native,
    positions,
    branches,
    camera,
    frames,
    load_masks,
    *,
    review=None,
):
    """Record distinct supporting pixels for each visible native mask and object pair."""
    lookup = {norm(name): int(k) for k, name in classes.items()}
    ignored = {
        "wall",
        "floor",
        "ceiling",
        "unknown",
        "unlabeled",
        "unlabelled",
        "background",
    }
    ignored_ids = [int(k) for k, name in classes.items() if norm(name) in ignored]
    labels = vertices["semantic_id"]
    owners = vertices["instance_id"]
    eligible = (owners > 0) & ~np.isin(labels, ignored_ids)
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    streams = []
    for lo, hi, poses in branches:
        ix = np.flatnonzero(eligible[lo:hi]) + lo
        streams.append((ix, positions[ix].astype("f4"), rgb[ix], poses))
    # Native mask labels can be sparse. Map only observed names shared by the two vocabularies.
    vocabulary = {int(k): lookup.get(norm(name), -1) for k, name in native.items()}
    observations = []
    groups = view_groups(branches, frames)
    for group, batch in enumerate(groups):
        for f in batch:
            depth = camera.depth(f)
            photo = camera.color(f).reshape(-1, 3)
            mask, terms, score = _aligned_masks(camera, load_masks(f), depth.shape)
            if review is not None:
                review.submit(group, f, depth, photo, mask, score)
            samples = []
            for ix, xyz, colours, poses in streams:
                if f not in poses:
                    continue
                local, px = visible(xyz, poses[f], camera, depth, photo, colours, 0)
                points = ix[local]
                keys, inv = np.unique(terms[px], return_inverse=True)
                codes = np.array(
                    [vocabulary.get(int(k), -1) for k in keys], dtype="i4"
                )[inv.ravel()]
                keep = (
                    (mask[px] > 0)
                    & (score[px] >= 0.32)
                    & (codes >= 0)
                    & (codes == labels[points])
                )
                points = points[keep]
                px = px[keep]
                samples.append(
                    np.column_stack(
                        (labels[points], sources[points], owners[points], mask[px], px)
                    )
                )
            if samples:
                observations.extend(
                    (group, f, *row) for row in _frame_counts(np.vstack(samples))
                )
    return np.asarray(observations, dtype="i8").reshape(-1, 7)


def camera_relations(rows):
    """Compare IDs in the same frame and keep one strongest observation per spatial group."""
    frames = defaultdict(lambda: defaultdict(Counter))
    for group, frame, word, _, oid, mask, count in rows:
        if oid > 0:
            frames[group, frame, word][oid][mask] += int(count)
    pairs = defaultdict(dict)
    for (group, frame, word), objects in frames.items():
        dominant = {}
        for oid, masks in objects.items():
            mask, n = masks.most_common(1)[0]
            if n >= 8 and n >= 0.72 * sum(masks.values()):
                dominant[oid] = (mask, n)
        for left, right in combinations(sorted(dominant), 2):
            a, na = dominant[left]
            b, nb = dominant[right]
            pair = pairs[int(word), int(left), int(right)]
            weight = min(na, nb)
            if weight > abs(pair.get(group, 0)):
                pair[group] = weight if a == b else -weight
    return {key: tuple(groups.values()) for key, groups in pairs.items()}


def _compatible(xyz, rgb, native, fragment, anchor):
    sample = fragment[:: max(1, int(np.ceil(len(fragment) / 1900)))]
    small = xyz[sample]
    broad = xyz[anchor]
    distance, hit = cKDTree(broad).query(small, workers=1)
    d10, d50 = np.quantile(distance, [0.1, 0.5])
    if d10 >= 0.12 or d50 >= 0.32:
        return False, d50
    labels, counts = np.unique(native[anchor][native[anchor] > 0], return_counts=True)
    shared = labels[counts >= max(5, 0.04 * counts.sum())]
    if np.isin(native[sample], shared).mean() >= 0.55:
        return True, d50
    near = distance < 0.1
    if near.mean() <= 0.28:
        return False, d50
    low, high = np.quantile(broad, [0.015, 0.985], axis=0)
    inside = ((small >= low - 0.095) & (small <= high + 0.095)).all(1)
    colour = np.median(np.abs(rgb[sample[near]] - rgb[anchor[hit[near]]]).mean(1))
    return inside.mean() > 0.60 and colour < 45, d50


def associate(
    vertices,
    classes,
    observations,
    separate,
    *,
    measured_count=None,
    protect_devices=True,
):
    """Update only matching owner/word pairs, including attached points after the measured prefix."""
    n = len(vertices) if measured_count is None else measured_count
    if not 0 < n <= len(vertices):
        raise ValueError("Invalid measured point count")
    v = vertices[:n]
    words, owners = v["semantic_id"], v["instance_id"]
    locked = set(owners[v["grounded_name_id"] > 0])
    if protect_devices:
        devices = [
            int(k)
            for k, name in classes.items()
            if name.strip().lower() in PROTECTED | {"display"}
        ]
        locked.update(owners[np.isin(words, devices)])
    xyz = np.column_stack([v[k] for k in "xyz"]).astype("f4")
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")]).astype("f4")
    native = v["native_source_instance_id"]
    totals = Counter(owners[owners > 0])
    apart = {tuple(sorted((i, j))) for i, j, count in separate if count > 0}
    relations = camera_relations(observations)
    apart.update((i, j) for (_, i, j), votes in relations.items() if min(votes) < 0)
    candidates = []
    for (word, i, j), votes in relations.items():
        if (i, j) in apart or i in locked or j in locked:
            continue
        support = sum(min(v, 150) for v in votes)
        if support < 18:
            continue
        a = np.flatnonzero((owners == i) & (words == word))
        b = np.flatnonzero((owners == j) & (words == word))
        if (
            min(len(a), len(b)) < 10
            or min(len(a) / totals[i], len(b) / totals[j]) < 0.7
        ):
            continue
        if len(a) > len(b):
            a, b = b, a
            i, j = j, i
        good, d50 = _compatible(xyz, rgb, native, a, b)
        if good:
            candidates.append((-len(votes), -support, d50, i, j, word))
    result = vertices["instance_id"].copy()
    retired = set()
    members = defaultdict(set)
    accepted = []
    for minus_views, minus_support, distance, i, j, word in sorted(candidates):
        # No merge chains or groups containing a directly observed separation.
        if i in retired or j in retired or i in members:
            continue
        if any(tuple(sorted((i, other))) in apart for other in members[j]):
            continue
        members[j].add(i)
        retired.add(i)
        mask = (vertices["semantic_id"] == word) & (vertices["instance_id"] == i)
        result[mask] = j
        accepted.append(
            {
                "word": word,
                "source": i,
                "target": j,
                "groups": -minus_views,
                "support": -minus_support,
                "median_distance_m": float(distance),
            }
        )
    return result, accepted
