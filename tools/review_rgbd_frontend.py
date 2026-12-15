"""Run RGB-D review on a copy of an open semantic map, preserving acquisition poses."""

from contextlib import closing

import numpy as np
from compose_observation_review import compose
from multiview_track_binding import apply_links, collect
from owner_mask_core import off_plane, review_interiors, supported
from render_observed_camera import AlignedSensor
from rgbd_mask_refinement import refine_map
from track_geometry import review
from verified_rgbd_pose import VerifiedPose


def review_scene(vertices, classes, positions, branches, sensor, cache, frames, native):
    """Use aligned masks and RGB-D in a single registration, with one C2W stream per branch.

    Positions correspond to the measured vertex prefix. Streams may end early when a reconstruction has an unregistered tail. The tail can contain geometry
    from previous review passes. Class dictionaries map string IDs to free text.
    The returned pose table is scoped to the primary stream, never the device rig.
    """
    v = vertices
    n = len(positions)
    if (
        not 0 < n <= len(v)
        or not branches
        or branches[0][0] != 0
        or branches[-1][1] > n
    ):
        raise ValueError("Invalid measured streams")
    if any(
        l >= h or (i and branches[i - 1][1] != l)
        for i, (l, h, _) in enumerate(branches)
    ):
        raise ValueError("Expected consecutive nonempty streams")
    frames = sorted(set(frames))
    if not frames:
        raise ValueError("No selected observations")
    lo, hi, poses = branches[0]
    colors = np.column_stack([v[k][:hi] for k in ("red", "green", "blue")])
    fit = VerifiedPose(positions[:hi], colors)
    transforms = {}
    reports = {}
    with closing(AlignedSensor(sensor)) as cam:
        for f in frames:
            if f not in poses:
                continue
            d = cache.read(f)
            transforms[f], reports[f] = fit.refine(
                d["depth"], d["color"], cam.k, poses[f]
            )
        prop, count, seen, veto, _ = review_interiors(
            v[:n], classes, native, positions, branches, cam, frames, cache
        )
    good = off_plane(v[:n], positions, np.where(count >= 1, prop, 0), classes)
    idx = np.flatnonzero(good & supported(prop, count, seen, veto))
    interior = v["semantic_id"].copy()
    interior[idx] = prop[idx]
    updated = [(lo, hi, {**poses, **transforms}), *branches[1:]]

    def measure(rig):
        return collect(v, classes, positions, rig, sensor, cache, frames, native)

    links, rejected = review(
        v, classes, native, measure(branches), measure(updated), "relative"
    )
    associated = apply_links(v, classes, links)

    def masks(correction):
        pred, _ = refine_map(
            v,
            classes,
            n,
            positions,
            branches,
            sensor,
            cache,
            frames,
            native,
            poses=correction,
        )
        return pred["clean"]

    words, owners, stats = compose(
        v,
        classes,
        n,
        positions,
        associated,
        masks(transforms),
        interior,
        other_mask=masks(None),
    )
    result = v.copy()
    result["instance_id"] = owners
    result["semantic_id"] = result["display_semantic_id"] = words
    return (
        result,
        transforms,
        {
            "counts": stats,
            "pose_checks": reports,
            "linked": links,
            "rejected": rejected,
        },
    )
