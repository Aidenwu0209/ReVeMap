"""CPU-only independent-view review for ambiguous measured door surfaces."""

from contextlib import closing

import cv2
import numpy as np
from curtain_camera_masks import (
    class_ids,
    dense_votes,
    native_votes,
    open_votes,
)
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from view_consensus import visible


def representatives(xyz, size):
    _, first, inverse = np.unique(
        np.floor(xyz / size).astype(np.int32),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    return first, inverse.ravel()


def geometry(points, colors, anchor_xyz, anchor_rgb):
    """Nearest curtain-labelled surface samples, after 3D and local colour checks."""
    n = len(points)
    close = np.zeros(n, dtype="u1")
    very_close = np.zeros(n, dtype="u1")
    neighbors = np.full((n, 4), -1, dtype=np.int32)
    if not len(anchor_xyz):
        return close, very_close, neighbors
    k = min(14, len(anchor_xyz))
    distances, ix = cKDTree(anchor_xyz).query(
        points, k=np.arange(1, k + 1), distance_upper_bound=0.25
    )
    valid = ix < len(anchor_xyz)
    idx = np.minimum(ix, len(anchor_xyz) - 1)
    dc = np.linalg.norm(anchor_rgb[idx].astype("f4") - colors[:, None], axis=2)
    usable = valid & (dc < 66) & (distances <= 0.19)
    tight = valid & (dc < 47) & (distances <= 0.115)
    close[:] = usable.sum(1)
    very_close[:] = tight.sum(1)
    ranking = np.argsort(np.where(usable, distances + 0.001 * dc, np.inf), axis=1)
    for j in range(min(4, k)):
        loc = ranking[:, j]
        sel = usable[np.arange(n), loc]
        neighbors[sel, j] = idx[sel, loc[sel]]
    return close, very_close, neighbors


def view_frames(poses, native, cached, opened, excluded, sample):
    """Spend part of the camera budget on additional viewpoints, with strict pairwise baseline."""
    all_frames = sorted(set(poses) - excluded)
    if not all_frames:
        return []
    raw = set(all_frames[:: max(1, len(all_frames) // 320)])
    pools = [
        sorted(cached & set(all_frames)),
        sorted((native | opened) & set(all_frames) - cached),
        sorted(raw - native - opened - cached),
    ]
    ranking = []
    for group in pools:
        scores = []
        frames = []
        for f in group:
            p = poses[f]
            v = (sample - p[:3, 3]) @ p[:3, :3]
            ok = (
                (v[:, 2] > 0.24)
                & (v[:, 2] < 5.8)
                & (np.abs(v[:, 0]) < 0.64 * v[:, 2])
                & (np.abs(v[:, 1]) < 0.5 * v[:, 2])
            )
            if ok.sum() >= min(3, len(sample)):
                scores.append(float(ok.mean()))
                frames.append(f)
        ranking.append((frames, np.array(scores)))
    chosen = []
    centers = []
    for _ in range(24):
        for frames, score in ranking:
            if not frames:
                continue
            p = np.asarray([poses[f][:3, 3] for f in frames])
            if centers:
                ds = np.min(
                    np.linalg.norm(p[:, None] - np.asarray(centers), axis=2), axis=1
                )
                value = np.where(ds >= 0.12, score * (0.6 + np.minimum(1, ds)), 0)
            else:
                value = score
            j = int(value.argmax())
            if value[j] <= 0:
                continue
            chosen.append(frames[j])
            centers.append(p[j])
    return chosen


def local_features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")
    gx = np.abs(cv2.Sobel(gray, -1, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, -1, 0, 1, ksize=3))
    a = cv2.blur(gx, (13, 13))
    b = cv2.blur(gy, (13, 13))
    return ((a > 1.18 * b) & (a > 10)).ravel(), ((b > 1.8 * a) & (b > 19)).ravel()


def policy(
    observed,
    positive,
    negative,
    model_confirmed,
    raw_context,
    local,
    close,
    tight,
    folds,
    slats,
):
    """Decide once per measured cell using positive, conflicting, and contextual evidence."""
    pos = positive.astype(int)
    neg = negative.astype(int)
    ctx = raw_context.astype(int)
    # A repeated direct curtain observation is strongest. Agreement among independent
    # cameras plus a nearby curtain surface can overcome one opposing native mask.
    direct = (pos >= 2) & (pos >= 2 * neg) & ((close >= 3) | (model_confirmed >= 3))
    # In a coherent area of locally similar curtain samples, permit two independent
    # RGB-D reobservations of both the candidate and its neighbours.
    continuity = (
        (tight >= 5) & (ctx >= 2) & (local >= 2) & ((folds >= 1) | (tight >= 9))
    )
    continuity &= (neg == 0) | ((pos >= 2) & (pos >= 2 * neg))
    # Strong horizontal striping with contrary door evidence is a louver warning.
    stable = (observed >= 2) & ~((slats >= 2) & (neg > 0) & (pos < 3))
    return stable & (direct | continuity)


def occupancy(source, door_rows, curtain_rows):
    registered, colors = source["registered"], source["rgb"]
    cells = []
    anchors = []
    owners = []
    anchor_owners = []
    vertices = []
    inverse = []
    close = []
    tight = []
    neighbors = []
    nc = na = 0
    for branch, (lo, hi, _) in enumerate(source["branches"]):
        candidate = door_rows[(door_rows >= lo) & (door_rows < hi)]
        anchored = curtain_rows[(curtain_rows >= lo) & (curtain_rows < hi)]
        if not len(candidate):
            continue
        i, iv = representatives(registered[candidate], 0.032)
        ci = candidate[i]
        ai = (
            anchored[representatives(registered[anchored], 0.035)[0]]
            if len(anchored)
            else anchored
        )
        broad, strong, nn = geometry(
            registered[ci], colors[ci].astype("f4"), registered[ai], colors[ai]
        )
        close.extend(broad)
        tight.extend(strong)
        neighbors.append(np.where(nn >= 0, nn + na, -1))
        cells.extend(ci)
        anchors.extend(ai)
        vertices.extend(candidate)
        inverse.extend(iv + nc)
        owners.extend([branch] * len(ci))
        anchor_owners.extend([branch] * len(ai))
        nc += len(ci)
        na += len(ai)
    if not cells:
        return None
    return {
        "candidate": np.asarray(cells, int),
        "anchor": np.asarray(anchors, int),
        "owner": np.asarray(owners, int),
        "anchor_owner": np.asarray(anchor_owners, int),
        "vertices": np.asarray(vertices, int),
        "inverse": np.asarray(inverse, int),
        "close": np.asarray(close),
        "tight": np.asarray(tight),
        "neighbors": np.concatenate(neighbors),
    }


def project_group(xyz, color, indices, pose, cam, depth, photo):
    if not len(indices):
        return indices, indices
    indices_local, pixel = visible(
        xyz[indices], pose, cam, depth, photo.reshape(-1, 3), color[indices], 0
    )
    return indices[indices_local], pixel


def update_context(counts, cell, pixel, anchor_pixels, neighbor, photo):
    if not len(anchor_pixels):
        return
    pixels = np.where(neighbor >= 0, anchor_pixels[np.maximum(neighbor, 0)], -1)
    width = photo.shape[1]
    distance = np.abs(pixels % width - (pixel % width)[:, None]) + np.abs(
        pixels // width - (pixel // width)[:, None]
    )
    together = (pixels >= 0) & (distance >= 2) & (distance <= 48)
    counts["context"][cell] += together.sum(1) >= 2
    colors = photo.reshape(-1, 3)
    difference = colors[np.maximum(pixels, 0)].astype("i2") - colors[
        pixel, None
    ].astype("i2")
    similar = together & (np.linalg.norm(difference, axis=2) < 54)
    counts["local"][cell] += similar.sum(1) >= 2


def propose(source, layers, native, opened):
    v = source["v"]
    classes = source["names"]
    sem = v["semantic_id"]
    color = source["rgb"]
    xyz = source["registered"]
    curtain = class_ids(classes, ("curtain",))
    doors = class_ids(classes, ("door",))
    eligible = np.isin(sem, doors)
    if "grounded_name_id" in v.dtype.names:
        eligible &= v["grounded_name_id"] <= 0
    mark = np.flatnonzero(eligible)
    empty = (
        np.empty(0, "i4"),
        [],
        curtain[0] if curtain else 0,
        {"eligible_door_vertices": len(mark)},
    )
    if not len(mark) or not curtain:
        return empty
    groups = occupancy(source, mark, np.flatnonzero(np.isin(sem, curtain)))
    if groups is None:
        return empty
    ci, ai = groups["candidate"], groups["anchor"]
    cpos, apos = xyz[ci], xyz[ai]
    crgb, argb = color[ci], color[ai]
    n = len(ci)
    native_ids = set(native[1]) if native is not None else set()
    prior = set(layers[0][1]) | set(layers[1][1])
    fresh = set(layers[2][1])
    reserved = {frame + d for frame in source["excluded"] for d in range(-3, 4)}
    sample = cpos[np.linspace(0, n - 1, min(600, n), dtype=int)]
    frames = view_frames(
        source["poses"], native_ids | fresh, prior, set(opened), reserved, sample
    )
    neighbors = groups["neighbors"]
    anchor_needed = np.zeros(len(ai), bool)
    anchor_needed[np.unique(neighbors[neighbors >= 0])] = True
    counts = {
        key: np.zeros(n, "u1")
        for key in (
            "seen",
            "positive",
            "negative",
            "models",
            "context",
            "local",
            "fold",
            "slat",
        )
    }
    with closing(AlignedSensor(source["sensor"])) as camera:
        for f in frames:
            depth = camera.depth(f)
            photo = camera.color(f)
            anchors_seen = np.full(len(ai), -1, "i4")
            indices = []
            pixels = []
            for branch, (_, _, poses) in enumerate(source["branches"]):
                if f not in poses:
                    continue
                cells, xy = project_group(
                    cpos,
                    crgb,
                    np.flatnonzero(groups["owner"] == branch),
                    poses[f],
                    camera,
                    depth,
                    photo,
                )
                indices.extend(cells)
                pixels.extend(xy)
                ids, xy = project_group(
                    apos,
                    argb,
                    np.flatnonzero((groups["anchor_owner"] == branch) & anchor_needed),
                    poses[f],
                    camera,
                    depth,
                    photo,
                )
                anchors_seen[ids] = xy
            if not indices:
                continue
            ids = np.asarray(indices, int)
            pixels = np.asarray(pixels, int)
            positive = np.zeros(camera.shape, "u1")
            negative = np.zeros(camera.shape, "u1")
            masks = [dense_votes(s, f, camera.shape) for s in layers] + [
                native_votes(native, f, camera),
                open_votes(opened, f, camera),
            ]
            for observation in masks:
                if observation is not None:
                    positive += observation[0]
                    negative += observation[1]
            p = positive.ravel()[pixels]
            q = negative.ravel()[pixels]
            counts["seen"][ids] += 1
            counts["positive"][ids] += p > q
            counts["negative"][ids] += q > p
            counts["models"][ids] += np.minimum(2, p) * (p > q)
            folds, slats = local_features(photo)
            counts["fold"][ids] += folds[pixels]
            counts["slat"][ids] += slats[pixels]
            update_context(counts, ids, pixels, anchors_seen, neighbors[ids], photo)
    accept = policy(
        counts["seen"],
        counts["positive"],
        counts["negative"],
        counts["models"],
        counts["context"],
        counts["local"],
        groups["close"],
        groups["tight"],
        counts["fold"],
        counts["slat"],
    )
    rows = groups["vertices"]
    iv = groups["inverse"]
    consistent = np.linalg.norm(color[rows].astype("f4") - crgb[iv], axis=1) < 48
    picked = np.sort(rows[accept[iv] & consistent].astype("i4"))
    if len(picked) == len(mark):
        picked = picked[1:]
    info = {
        "eligible_door_vertices": len(mark),
        "cells": n,
        "accepted_cells": int(accept.sum()),
        "additional_frames": [f for f in frames if f not in prior],
        "new_model_frames": [f for f in frames if f in fresh],
    }
    return picked, frames, curtain[0], info
