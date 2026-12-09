"""Keep a physical door beneath a local drape, with separate observed surface evidence."""

from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def backdrop_components(xyz, rgb, up):
    first = np.unique(np.floor(xyz / 0.065).astype("i4"), axis=0, return_index=True)[1]
    centers = xyz[first]
    colors = rgb[first].astype("f4")
    tree = cKDTree(centers)
    edges = tree.query_pairs(0.175, output_type="ndarray")
    if len(edges):
        distances = np.linalg.norm(colors[edges[:, 0]] - colors[edges[:, 1]], axis=1)
        edges = edges[distances < 78]
    graph = coo_matrix(
        (np.ones(len(edges), dtype="u1"), (edges[:, 0], edges[:, 1])),
        shape=(len(centers), len(centers)),
    )
    _, group = connected_components(graph, directed=False)
    broad = np.zeros(len(centers), bool)
    dimensions = []
    for tag, count in Counter(group).items():
        if count < 12:
            continue
        ids = np.flatnonzero(group == tag)
        surface = centers[ids]
        elevation = surface @ up
        floor = surface - elevation[:, None] * up
        floor -= np.mean(floor, axis=0)
        direction = np.linalg.svd(floor, full_matrices=False)[2][0]
        width = float(np.diff(np.percentile(floor @ direction, [3, 97]))[0])
        height = float(np.diff(np.percentile(elevation, [3, 97]))[0])
        is_broad = width >= 1.8 and height >= 1.0 and width >= 0.85 * height
        broad[ids] = is_broad
        dimensions.append(
            {
                "cells": int(count),
                "width_m": width,
                "height_m": height,
                "broad": is_broad,
            }
        )
    return tree, colors, broad, dimensions


def continuous_backdrop(registered, colors, branches, word, candidate, curtain):
    retained = []
    details = []
    for lo, hi, poses in branches:
        ids = candidate[(candidate >= lo) & (candidate < hi)]
        anchor = np.flatnonzero(word[lo:hi] == curtain) + lo
        if not len(anchor) or not len(ids) or not poses:
            continue
        gravity = np.median(np.array([pose[:3, 1] for pose in poses.values()]), axis=0)
        norm = np.linalg.norm(gravity)
        if norm < 0.2:
            continue
        tree, rgb, broad, dimensions = backdrop_components(
            registered[anchor], colors[anchor], gravity / norm
        )
        k = np.arange(1, min(64, len(broad)) + 1)
        _dist, nearest = tree.query(registered[ids], k=k, distance_upper_bound=0.36)
        valid = nearest < len(broad)
        index = np.minimum(nearest, len(broad) - 1)
        delta = np.linalg.norm(rgb[index] - colors[ids, None].astype("f4"), axis=2)
        matches = valid & broad[index] & (delta < 78)
        accepted = matches.sum(axis=1) >= 3
        retained.append(ids[accepted])
        details.append(
            {
                "proposed": len(ids),
                "promoted": int(accepted.sum()),
                "components": sorted(dimensions, key=lambda d: -d["cells"])[:12],
            }
        )
    return (
        np.sort(np.concatenate(retained)).astype("i4")
        if retained
        else np.empty(0, "i4")
    ), details
