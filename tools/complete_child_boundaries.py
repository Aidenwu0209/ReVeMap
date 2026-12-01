"""Extend a measured child only where separated RGB-D views identify the same silhouette."""
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from multiview_surface_labels import observed_pixels


def projected_rows(rows, observation_xyz, branches, frame, camera, depth):
    visible_rows, pixels = [], []
    for start, stop, poses in branches:
        if frame not in poses:
            continue
        members = rows[(rows >= start) & (rows < stop)]
        local, pix = observed_pixels(observation_xyz[members], poses[frame], camera, depth)
        visible_rows.append(members[local])
        pixels.append(pix)
    if not pixels:
        empty = np.empty(0, dtype="i8")
        return empty, empty
    return np.concatenate(visible_rows), np.concatenate(pixels)


def image_supported_rows(rows, geometry, colors, branches, frame, camera, depth, photo):
    visible, pixels = [], []
    for start, stop, poses in branches:
        if frame not in poses:
            continue
        idx = rows[(rows >= start) & (rows < stop)]
        pose = poses[frame]
        p = (geometry[idx] - pose[:3, 3]) @ pose[:3, :3]
        z = p[:, 2]
        u = np.rint(camera.k[0, 0] * p[:, 0] / np.maximum(z, 0.15) + camera.k[0, 2]).astype("i4")
        v = np.rint(camera.k[1, 1] * p[:, 1] / np.maximum(z, 0.15) + camera.k[1, 2]).astype("i4")
        h, w = depth.shape
        ix = np.flatnonzero((z > 0.20) & (z < 6.0) & (u >= 1) & (u < w-1) & (v >= 1) & (v < h-1))
        pix = v[ix] * w + u[ix]
        measured = depth.ravel()[pix] * .001
        consistent = np.mean(np.abs(photo.reshape(-1, 3)[pix].astype("i2") - colors[idx[ix]]), axis=1) <= 28
        ok = consistent & ((measured == 0) | ((z[ix] <= measured + .025) & (z[ix] >= measured - .10)))
        visible.append(idx[ix[ok]])
        pixels.append(pix[ok])
    return (np.concatenate(visible), np.concatenate(pixels)) if pixels else (np.empty(0,"i8"), np.empty(0,"i8"))


def witnessed_additions(seed, offered, obj, observation_xyz, colors, nearby, branches, camera, bank, ledger, matching_masks):
    frames = set(obj["frames"])
    allowed = set(obj["paired_terms"])
    hits, centers, additional = [], [], []
    outside = np.zeros(len(offered), bool)
    for record in ledger["frames"]:
        frame = record["frame_id"]
        if frame not in frames or frame not in branches[0][2]:
            continue
        depth = camera.depth(frame)
        _, core = projected_rows(seed, observation_xyz, branches, frame, camera, depth)
        core = np.unique(core)
        if len(core) < 6:
            continue
        choices = []
        for terms, _, mask in matching_masks(bank / record["file"], record, camera):
            if not set(terms) <= allowed:
                continue
            supported = int(np.count_nonzero(mask.ravel()[core]))
            if supported >= max(6, 0.70 * len(core)):
                choices.append((supported, mask))
        if not choices:
            continue
        # A candidate must be inside all independently matched masks for these core pixels.
        best = max(n for n, _ in choices)
        silhouette = np.logical_and.reduce([mask for n, mask in choices if n >= 0.90 * best]).astype("u1")
        inner = cv2.erode(silhouette, np.ones((3, 3), "u1"))
        outer = cv2.dilate(silhouette, np.ones((7, 7), "u1"))
        rows, pixels = projected_rows(offered, observation_xyz, branches, frame, camera, depth)
        pos = np.searchsorted(offered, rows)
        votes = np.zeros(len(offered), bool)
        votes[pos] = inner.ravel()[pixels] > 0
        outside[pos] |= outer.ravel()[pixels] == 0
        seen, pix = image_supported_rows(offered[nearby], observation_xyz, colors, branches, frame, camera, depth, camera.color(frame))
        slots = np.searchsorted(offered, seen)
        fallback = np.zeros(len(offered), bool)
        fallback[slots] = inner.ravel()[pix] > 0
        outside[slots] |= outer.ravel()[pix] == 0
        additional.append(fallback)
        hits.append(votes)
        centers.append(branches[0][2][frame][:3, 3])
    confirmed = np.zeros(len(offered), bool)
    for a, b in combinations(range(len(hits)), 2):
        if np.linalg.norm(centers[a] - centers[b]) >= 0.04:
            confirmed |= (hits[a] & hits[b]) | (hits[a] & additional[b]) | (additional[a] & hits[b])
            for c in range(b+1,len(hits)):
                if min(np.linalg.norm(centers[a]-centers[c]),np.linalg.norm(centers[b]-centers[c])) >= 0.04:
                    confirmed |= additional[a] & additional[b] & additional[c]
    return offered[confirmed & ~outside]


def extend_child_boundaries(vertices, classes, patch, objects, xyz, observation_xyz, branches, camera, bank, ledger, matching_masks):
    if not objects:
        return patch
    ids, semantic = vertices["instance_id"], vertices["semantic_id"]
    lookup = {str(name).casefold(): int(k) for k, name in classes.items()}
    protected = {lookup[t] for t in ("door", "window", "curtain", "showercurtain", "shower curtain", "wall", "floor", "ceiling") if t in lookup}
    unnamed = {lookup[t] for t in ("unknown", "unlabeled", "unlabelled") if t in lookup}
    occupied = np.zeros(len(vertices), bool)
    occupied[patch["index"]] = True
    colors = np.column_stack([vertices[k] for k in ('red','green','blue')]).astype('i2')
    proposals = []
    for obj in objects:
        oid, parent = obj["instance_id"], obj["parent_instance_id"]
        seed = patch["index"][patch["instance_id"] == oid]
        if not len(seed):
            continue
        label = int(patch["semantic_id"][patch["instance_id"] == oid][0])
        owner_code = lookup.get(obj["parent_label"])
        # Opposing surfaces and all unrelated positive owners retain their earlier identity.
        eligible = ~occupied & ((ids == parent) | (ids <= 0)) & ~np.isin(semantic, list(protected))
        limit = min(0.12, max(0.055, 0.25 * np.linalg.norm(np.ptp(xyz[seed], axis=0))))
        low, high = xyz[seed].min(axis=0) - limit, xyz[seed].max(axis=0) + limit
        offered = np.flatnonzero(eligible & np.all((xyz >= low) & (xyz <= high), axis=1))
        if not len(offered):
            continue
        distance = cKDTree(xyz[seed]).query(xyz[offered], distance_upper_bound=limit)[0]
        keep = np.isfinite(distance)
        nearby = distance[keep] <= 0.055
        offered = offered[keep]
        if not len(offered):
            continue
        accepted = witnessed_additions(seed, offered, obj, observation_xyz, colors, nearby, branches, camera, bank, ledger, matching_masks)
        if len(accepted):
            # A nonempty open word, such as a named component, may share the physical ID.
            # Keep that word unless it is the label of the original carrier.
            labels = semantic[accepted].copy()
            labels[np.isin(labels, list(unnamed | ({owner_code} if owner_code is not None else set())))] = label
            proposals.append((obj, accepted, labels))
    if not proposals:
        return patch
    count = np.zeros(len(vertices), "u1")
    for _, rows, _ in proposals:
        np.add.at(count, rows, 1)
    parts = {k: [v] for k, v in patch.items()}
    for obj, rows, labels in proposals:
        unique = count[rows] == 1
        rows, labels = rows[unique], labels[unique]
        if not len(rows):
            continue
        obj["boundary_vertices"] = int(len(rows))
        obj["vertices"] += len(rows)
        delta = {"index": rows, "instance_id": np.full(len(rows), obj["instance_id"]),
                 "semantic_id": labels, "parent_instance_id": ids[rows], "previous_semantic_id": semantic[rows]}
        for k, values in delta.items():
            parts[k].append(values)
    result = {k: np.concatenate(v).astype(patch[k].dtype, copy=False) for k,v in parts.items()}
    order = np.argsort(result["index"], kind="stable")
    return {k:v[order] for k,v in result.items()}
