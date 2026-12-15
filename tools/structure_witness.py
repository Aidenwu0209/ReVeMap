"""Require multiview RGB-D support before extending structural labels into camera gaps."""

import numpy as np
from heavy_rgbd_camera import STRUCTURE, view_groups, word_lookup
from rgbd_mask_refinement import refine_masks
from view_consensus import visible


def structure_counts(
    vertices, classes, native, positions, poses, camera, cache, frames
):
    """Evaluate only the primary registered stream, counting camera centres once."""
    if len(vertices) != len(positions):
        raise ValueError("Primary stream misaligned")
    terms = vertices["semantic_id"]
    lookup = word_lookup(native, classes)
    sel = np.isin(
        terms, [int(k) for k, t in classes.items() if t.strip().casefold() in STRUCTURE]
    )
    votes = np.zeros(len(sel), "i4")
    conflicts = votes.copy()
    ix = np.flatnonzero(sel)
    if not len(ix):
        return sel, votes, conflicts
    rgb = np.column_stack([vertices[k][ix] for k in ("red", "green", "blue")])
    pts = positions[ix]
    for group in view_groups([(0, len(pts), poses)], frames):
        yes = np.zeros(len(sel), bool)
        no = yes.copy()
        for f in group:
            d = cache.read(f)
            j, pix = visible(
                pts, poses[f], camera, d["depth"], d["color"].reshape(-1, 3), rgb, 0
            )
            sem, _, cf, _ = refine_masks(
                d["depth"], d["color"], d["semantic"], d["instance"], d["confidence"]
            )
            names = sem.ravel()[pix]
            keep = (cf.ravel()[pix] >= 0.60) & (names < len(lookup))
            target = lookup[names[keep]]
            mapped = ix[j[keep]]
            same = target == terms[mapped]
            yes[mapped[same]] = True
            no[mapped[(target > 0) & ~same]] = True
        votes += yes & ~no
        conflicts += no
    return sel, votes, conflicts


def eligible_projection(labels, classes, structural, votes, conflicts):
    """Keep work surfaces in their original footprint so gaps can still belong to devices."""
    if not labels.shape == structural.shape == votes.shape == conflicts.shape:
        raise ValueError("Inconsistent projection evidence")
    supports = {
        "desk",
        "table",
        "work table",
        "workbench",
        "work surface",
        "desktop",
        "tabletop",
        "countertop",
    }
    fixed = np.isin(
        labels, [int(k) for k, t in classes.items() if t.strip().casefold() in supports]
    )
    return (~fixed) & ((~structural) | ((votes > 0) & (votes > conflicts)))
