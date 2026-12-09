"""Recover shelf-boundary points from independent, depth-verified camera evidence."""

import numpy as np
from scipy.spatial import cKDTree

SHELF_WORDS = {
    "book shelf",
    "book shelves",
    "bookcase",
    "bookshelf",
    "bookshelves",
    "shelf",
    "shelves",
    "shelving",
    "shelving unit",
}
WEAK_WORDS = {"", "unknown", "unlabeled", "unlabelled", "unclassified", "void"}


def term_ids(classes, terms):
    return [int(k) for k, word in classes.items() if word.casefold().strip() in terms]


def geometry(vertices, previous_words, raw_words, classes, general):
    inverse = general["inverse"]
    xyz = general["xyz"]
    colors = general["rgb"].astype("f4")
    n = len(xyz)
    words = vertices["semantic_id"]
    family = term_ids(classes, SHELF_WORDS)
    old = np.isin(previous_words, family)
    prior = np.isin(raw_words, family)
    current = np.isin(words, family)
    source = current | old | prior
    if not np.any(source):
        return None
    counts = np.bincount(inverse, minlength=n)
    votes = np.bincount(inverse[source], minlength=n)
    anchors = np.flatnonzero((votes >= 1) & (votes >= 0.55 * counts))
    if not len(anchors):
        return None
    # Each cell inherits an actual local literal from its own map vocabulary.
    vote_term = np.where(current, words, np.where(old, previous_words, raw_words))
    anchor_term = np.zeros(n, "i4")
    amount = np.zeros(n, "i4")
    for group in sorted(family):
        number = np.bincount(inverse[source & (vote_term == group)], minlength=n)
        better = number > amount
        anchor_term[better] = group
        amount[better] = number[better]
    dist, loc = cKDTree(xyz[anchors]).query(xyz, k=1)
    near = anchors[loc]
    diff = np.abs(colors - colors[near]).mean(1)
    eligible = np.isin(words, term_ids(classes, {"wall"} | WEAK_WORDS))
    if "grounded_name_id" in vertices.dtype.names:
        eligible &= vertices["grounded_name_id"] <= 0
    candidate = eligible & (
        ((old | prior) & (dist[inverse] <= 0.17) & (diff[inverse] <= 49))
        | ((dist[inverse] <= 0.115) & (diff[inverse] <= 30))
    )
    if not candidate.any():
        return None
    indices = np.flatnonzero(candidate).astype("i4")
    selection = np.unique(inverse[indices])
    return {
        "index": indices,
        "cells": selection,
        "owner_cell": near,
        "anchors": anchors,
        "target": anchor_term[near],
        "old": old,
        "original": prior,
        "distance": dist,
        "color_gap": diff,
    }


def propose(vertices, previous_words, raw_words, general, geo, evidence):
    """Return original-vertex indices and semantic IDs; already assigned object IDs are preserved."""
    if geo is None:
        return np.empty(0, "i4"), np.empty(0, vertices["semantic_id"].dtype)
    index = geo["index"]
    cell = general["inverse"][index]
    old = geo["old"][index]
    raw = geo["original"][index]
    sup = evidence["support"][cell]
    wall = evidence["wall"][cell]
    fresh = evidence["fresh"][cell]
    mask = evidence["open_mask"][cell]
    depth_line = evidence["rgbd_link"][cell]
    seen = evidence["seen"][cell]
    close = (geo["distance"][cell] <= 0.115) & (geo["color_gap"][cell] <= 30)
    # At least two spatially separated cameras must identify shelf geometry. Fresh votes or an
    # independently generated detector mask supply semantic evidence beyond the original map.
    supported = (sup >= 2) & (sup > 2 * wall) & (sup >= 0.28 * np.maximum(1, seen))
    independent = (fresh >= 1) | (mask >= 1)
    rescued = (old | raw) & supported & independent
    extended = (
        close
        & (sup >= 3)
        & (wall == 0)
        & (fresh >= 1)
        & (depth_line >= 1)
        & ((mask >= 1) | (fresh >= 2))
        & (sup >= 0.43 * np.maximum(1, seen))
    )
    keep = rescued | extended
    ix = index[keep]
    opt = np.where(
        old, previous_words[index], np.where(raw, raw_words[index], geo["target"][cell])
    )
    return ix, opt[keep].astype(vertices["semantic_id"].dtype)


def rgbd_links(candidate_pixels, anchor_pixels, candidate_ok, anchor_ok, depth, rgb):
    """A direct image-space path to an existing shelf must have continuous measured depth and RGB."""
    cy, cx = np.divmod(candidate_pixels, depth.shape[1])
    ay, ax = np.divmod(anchor_pixels, depth.shape[1])
    size = np.hypot(cy - ay, cx - ax)
    end0 = depth.ravel()[candidate_pixels].astype("f4")
    end1 = depth.ravel()[anchor_pixels].astype("f4")
    valid = (
        candidate_ok
        & anchor_ok
        & (size >= 1)
        & (size <= 34)
        & (end0 > 0)
        & (end1 > 0)
        & (np.abs(end0 - end1) < 125)
    )
    colors = rgb.reshape((-1, 3)).astype("i2", copy=False)
    first = colors[candidate_pixels]
    for t in (0.25, 0.5, 0.75, 1.0):
        y = np.rint(cy + (ay - cy) * t).astype("i4")
        x = np.rint(cx + (ax - cx) * t).astype("i4")
        p = y * depth.shape[1] + x
        obs = depth.ravel()[p].astype("f4")
        valid &= (obs > 0) & (np.abs(obs - ((1 - t) * end0 + t * end1)) <= 48)
        valid &= np.abs(colors[p] - first).mean(1) <= 39
    return valid
