"""Reconcile existing physical IDs using registered camera labels and native masks."""

import numpy as np
from instance_fragment_review import owner_stats, visible_words
from instance_fragment_review import sample as subsample
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FURNITURE = {
    "chair",
    "cabinet",
    "bed",
    "sofa",
    "table",
    "desk",
    "counter",
    "bookshelf",
    "picture",
    "refrigerator",
    "sink",
    "toilet",
    "bathtub",
    "otherfurniture",
    "window",
    "curtain",
    "door",
}
PROTECTED = {
    "laptop",
    "screen",
    "keyboard",
    "monitor",
    "computer",
    "table",
    "desk",
    "workbench",
    "work table",
}


def physical_components(xyz, indices):
    grid = np.floor(xyz[indices] / 0.069).astype(np.int64)
    grid -= grid.min(axis=0)
    shape = grid.max(axis=0) + 1
    voxels, inverse = np.unique(
        np.ravel_multi_index(grid.T, shape), return_inverse=True
    )
    centers = np.array(np.unravel_index(voxels, shape)).T
    edges = cKDTree(centers).query_pairs(1.76, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(edges), np.uint8), edges.T), shape=(len(voxels), len(voxels))
    )
    labels = connected_components(graph, directed=False)[1][inverse.ravel()]
    order = np.argsort(labels, kind="stable")
    chunks = np.split(indices[order], np.flatnonzero(np.diff(labels[order])) + 1)
    return sorted(chunks, key=len, reverse=True)


def refine_consensus(
    vertices, vocabulary, inverse, fresh, measured, relations, protect_devices=True
):
    words = vertices["semantic_id"]
    owners = vertices["instance_id"]
    if not len(vertices):
        return owners.copy(), {"changed_vertices": 0}
    n = len(inverse)
    if not 0 < n <= len(vertices):
        raise ValueError("Camera voxel index has an invalid length")
    camera_words, camera_ids, _ = visible_words(measured, len(fresh["term"]), 0.65)
    fresh_words = np.where(
        (fresh["votes"] > 0) & (fresh["share"] >= 0.62), fresh["term"], -1
    )
    apart = {tuple(sorted((a, b))) for a, b, count in relations["separate"] if count}
    same = {tuple(sorted((a, b))) for a, b, count in relations["same"] if count}
    xyz = np.column_stack([vertices[c] for c in "xyz"]).astype(np.float32)
    original_word, original_id = words[:n], owners[:n]
    native = vertices["native_source_instance_id"][:n]
    grounded = vertices["grounded_name_id"][:n]
    physical_ids, compact = np.unique(np.maximum(original_id, 0), return_inverse=True)
    compact = compact.ravel()
    dominant, total, _ = owner_stats(compact, original_word)
    active = grounded == 0
    if protect_devices:
        device_words = [int(k) for k, t in vocabulary.items() if t.lower() in PROTECTED]
        protected_ids = np.unique(
            original_id[np.isin(original_word, device_words) & (original_id > 0)]
        )
        active &= ~np.isin(original_id, protected_ids)
    result = owners.copy()
    for key, name in vocabulary.items():
        if name.lower() not in FURNITURE or (
            protect_devices and name.lower() in PROTECTED
        ):
            continue
        term = int(key)
        points = np.flatnonzero((original_word == term) & active)
        if len(points) < 20:
            continue
        term_count = np.bincount(
            compact[original_word == term], minlength=len(physical_ids)
        )
        for chunk in physical_components(xyz, points):
            if len(chunk) < 7:
                continue
            physical = original_id[chunk]
            candidate, count = np.unique(physical[physical > 0], return_counts=True)
            if not len(candidate):
                continue
            order = np.argsort(-count)
            candidate, count = candidate[order], count[order]
            compact_candidate = np.searchsorted(physical_ids, candidate)
            strong = (dominant[compact_candidate] == term) & (
                count >= max(7, min(45, 0.028 * len(chunk)))
            )
            if not strong.any():
                strong = (count >= max(15, 0.35 * len(chunk))) & (
                    term_count[compact_candidate] >= 0.20 * total[compact_candidate]
                )
            anchors = candidate[strong]
            if not len(anchors):
                continue
            cells = np.unique(inverse[chunk])
            camera_confirmed = (fresh_words[cells] == term) | (
                camera_words[cells] == term
            )
            if not (
                (len(cells) >= 8 and camera_confirmed.sum() >= 2)
                or ((native[chunk] > 0).sum() >= 17 and count.max() >= 24)
            ):
                continue
            owned = np.isin(physical, anchors)
            missing = chunk[~owned]
            if len(missing):
                distance, nearest = cKDTree(xyz[chunk[owned]]).query(
                    xyz[missing], workers=1
                )
                winner = physical[owned][nearest]
                cells_missing = inverse[missing]
                veto = (
                    (camera_words[cells_missing] == term)
                    & (camera_ids[cells_missing] > 0)
                    & (camera_ids[cells_missing] != winner)
                )
                meaningful = (original_id[missing] > 0) & (
                    dominant[compact[missing]] == term
                )
                accept = ~veto & (~meaningful | (distance < 0.08)) & (distance < 0.43)
                result[missing[accept]] = winner[accept]
            target = anchors[0]
            broad = chunk[physical == target]
            for small in anchors[1:]:
                key_pair = tuple(sorted((small, target)))
                if key_pair in apart:
                    continue
                fragment = chunk[physical == small]
                if len(fragment) <= 0.45 * term_count[
                    np.searchsorted(physical_ids, small)
                ] or len(broad) <= 1.22 * len(fragment):
                    continue
                sample = subsample(fragment, 900)
                dist = cKDTree(xyz[subsample(broad, 3000)]).query(
                    xyz[sample], workers=1
                )[0]
                nat_small = native[fragment]
                nat_small = nat_small[nat_small > 0]
                nat_large = native[broad]
                nat_large = nat_large[nat_large > 0]
                shared = 0
                if len(nat_small) and len(nat_large):
                    labels, ct = np.unique(nat_large, return_counts=True)
                    shared = np.isin(
                        nat_small, labels[ct >= max(5, 0.08 * len(nat_large))]
                    ).mean()
                camera_sees_small = (camera_ids[inverse[fragment]] == small) & (
                    camera_words[inverse[fragment]] == term
                )
                overlaps = (
                    (xyz[sample] >= np.min(xyz[broad], 0) - 0.075)
                    & (xyz[sample] <= np.max(xyz[broad], 0) + 0.075)
                ).all(1)
                supported = (key_pair in same or shared > 0.48) and np.median(
                    dist
                ) < 0.25
                coincident = (
                    np.mean(dist < 0.115) > 0.48
                    and overlaps.mean() > 0.64
                    and camera_sees_small.sum() < 0.08 * len(fragment)
                )
                if supported or coincident:
                    result[fragment] = target
    changed = np.flatnonzero(result[:n] != original_id)
    if len(changed) and n < len(vertices):
        distance, nearest = cKDTree(xyz[changed]).query(xyz[n:], workers=1)
        nearest = changed[nearest]
        follow = (
            (distance < 0.055)
            & (words[n:] == words[nearest])
            & (owners[n:] == owners[nearest])
        )
        result[n:][follow] = result[nearest[follow]]
    changed = np.flatnonzero(result != owners).astype(np.int32)
    return result, {
        "changed_vertices": len(changed),
        "protected_device_owners": bool(protect_devices),
    }
