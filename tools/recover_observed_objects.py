"""Recover multisource names and extend previously witnessed objects on measured vertices."""

import numpy as np
from scipy.spatial import cKDTree

from guard_scene_objects import check_scene_objects
from lift_scene_objects import lift_objects
from observed_color_guard import coordinates
from overlapping_names import preserve_attributed_surfaces


def adjacent_to_instance(base, semantic, instance, overlay):
    """Keep rows within 6 cm of two original points of the same named instance."""
    idx = overlay["index"]
    keep = np.zeros(len(idx), bool)
    xyz = coordinates(base)
    for code, ident in set(zip(overlay["label_id"], overlay["instance_id"])):
        seeds = np.flatnonzero((semantic == code) & (instance == ident))
        if ident <= 0 or len(seeds) < 12:
            continue
        loc = np.flatnonzero(
            (overlay["label_id"] == code) & (overlay["instance_id"] == ident)
        )
        distances, _ = cKDTree(xyz[seeds]).query(xyz[idx[loc]], k=2)
        keep[loc] = distances[:, 1] <= 0.06
    return {k: v[keep] for k, v in overlay.items()}


def recover(
    original,
    base,
    labels,
    instances,
    display_classes,
    native_classes,
    closed_classes,
    *,
    sensor,
    native_trajectory,
    discovery_dir,
    primary_trajectory,
    secondary_trajectory,
    source_index,
    mask_dir,
):
    """Compute disjoint additions against the same immutable open-map baseline."""
    options = dict(
        sensor=sensor,
        native_trajectory=native_trajectory,
        discovery_dir=discovery_dir,
        primary_trajectory=primary_trajectory,
        secondary_trajectory=secondary_trajectory,
        source_index=source_index,
    )

    def filter_proposal(proposal, classes):
        proposal = preserve_attributed_surfaces(
            original, labels, proposal, classes, native_classes, closed_classes
        )
        return check_scene_objects(
            original,
            base,
            labels,
            classes,
            proposal,
            native_classes,
            mask_dir,
            source_index,
            sensor,
            native_trajectory,
            primary_trajectory,
            secondary_trajectory,
        )

    paired, classes, pair_stats = lift_objects(
        original,
        base,
        labels,
        instances,
        display_classes,
        **options,
        corroborating_names=True,
    )
    paired, visibility = filter_proposal(paired, classes)
    pair_stats["native_visibility_check"] = visibility
    pair_stats["accepted_points"] = len(paired["index"])
    pair_stats["accepted_new_instance_ids"] = int(
        len(np.setdiff1d(paired["instance_id"], instances))
    )
    accepted_classes = set(map(int, display_classes)) | set(paired["label_id"])
    classes = {int(k): v for k, v in classes.items() if int(k) in accepted_classes}

    proposed, _, ext_stats = lift_objects(
        original,
        base,
        labels,
        instances,
        display_classes,
        **options,
        extend_existing=True,
    )
    proposed, visibility = filter_proposal(proposed, display_classes)
    extended = adjacent_to_instance(base, labels, instances, proposed)
    free = ~np.isin(extended["index"], paired["index"])
    extended = {k: v[free] for k, v in extended.items()}
    ext_stats["native_visibility_check"] = visibility
    ext_stats["accepted_points"] = len(extended["index"])
    ext_stats["extended_instances"] = int(len(np.unique(extended["instance_id"])))
    ext_stats["accepted_new_instance_ids"] = 0
    return paired, extended, classes, pair_stats, ext_stats
