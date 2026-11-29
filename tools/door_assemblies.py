"""Recover well-observed door surfaces and assign one instance to corroborated pairs of leaves."""

import re
from collections import Counter
from itertools import combinations

import numpy as np
from door_identity import POLICY, new_panel
from observed_color_guard import Sensor, coordinates
from retain_witnessed_doors import (
    estimated_poses,
    is_room_door,
    measured_witness,
    select_crops,
)

FOLD = re.compile(
    r"\b(?:bi[- ]?fold|folding|louv(?:er|re)(?:ed)?|double|slatted)\b", re.IGNORECASE
)


def leaf_views(record, native_code):
    boxes = {}
    named = set()
    for row in record["evidence"]:
        if not (
            row.get("executed")
            and row.get("valid")
            and row["candidate_instance_id"] == record["instance_id"]
            and row["sam_class_id"] == native_code
            and row["projected_instance_share"] >= 0.72
            and row["visible_points"] >= 80
            and is_room_door(row["label"])
        ):
            continue
        frame = int(row["frame_id"])
        boxes[frame] = np.asarray(row["bbox_rgb"], dtype=float)
        if FOLD.search(row["label"]):
            named.add(frame)
    return boxes, named


def shared_opening(a, b, up):
    if a["parent"] != b["parent"] or not a["parent"]:
        return False
    # Only accept paired folding or louvered leaves seen separately in the same views.
    if min(len(a["named"]), len(b["named"])) < 2:
        return False
    displacement = np.median(a["xyz"], axis=0) - np.median(b["xyz"], axis=0)
    separation = np.linalg.norm(displacement - (displacement @ up) * up)
    za, zb = [np.quantile(v["xyz"] @ up, [0.05, 0.95]) for v in (a, b)]
    if not (
        0.25 <= separation <= 2.4
        and min(za[1], zb[1]) - max(za[0], zb[0])
        >= 0.55 * min(np.diff(za)[0], np.diff(zb)[0])
    ):
        return False
    seen = []
    for frame in a["views"].keys() & b["views"].keys():
        left, right = sorted(
            (a["views"][frame], b["views"][frame]), key=lambda box: box[0] + box[2]
        )
        w = min(left[2] - left[0], right[2] - right[0])
        h = min(left[3] - left[1], right[3] - right[1])
        if w <= 0 or h <= 0:
            continue
        overlap_y = min(left[3], right[3]) - max(left[1], right[1])
        overlap_x = left[2] - right[0]
        if (
            overlap_y >= 0.5 * h
            and -5 * max(left[2] - left[0], right[2] - right[0])
            <= overlap_x
            <= 0.30 * w
        ):
            seen.append(frame)
    return len(seen) >= 3 and max(seen) - min(seen) >= 10


def credible_partial(c, direct, up, native_code):
    """Keep a partial door when the observed patch is coherent and competing opening labels are rare."""
    obj = c["obj"]
    if obj["frames"] < 6 or len(c["ix"]) < 0.15 * c["total"]:
        return False, {}
    eligible = {}
    for e in c["record"]["evidence"]:
        if (
            e.get("valid")
            and e.get("executed")
            and e["sam_class_id"] == native_code
            and e["candidate_instance_id"] == obj["native_id"]
            and e["visible_points"] >= 80
            and e["projected_instance_share"] >= 0.72
        ):
            eligible.setdefault(e["frame_id"], set()).add(e["label"].lower())
    competing = sum(
        any(
            re.search(
                r"\b(cabinet|cupboard|wardrobe|window|curtain|dresser|refrigerator)\b",
                v,
            )
            and not is_room_door(v)
            for v in labels
        )
        for labels in eligible.values()
    )
    if competing >= max(3, 0.18 * len(eligible)):
        return False, {}
    # Use spatially registered observations of this fragment and both dimensions of the patch.
    # Do not infer missing height outside the scanned portion of a door.
    limits = {
        **POLICY,
        "panel_min_retained_share": 0.15,
        "panel_min_positive_share": 0.65,
        "panel_min_direct_share": 0.28,
        "panel_min_height_m": 0.25,
        "panel_min_width_m": 0.15,
        "panel_min_axis_share": 0.14,
        "panel_min_cells": 12,
        "panel_min_connected_share": 0.60,
    }
    ok, _, detail = new_panel(c["xyz"], direct, c["total"], up, obj, limits)
    return ok, dict(detail, competing_frames=competing)


def assemble_leaves(
    native,
    tight,
    native_classes,
    refined_classes,
    records,
    trajectory,
    sensor_path,
    base_sem,
    base_inst,
    spatial_ix,
    spatial_ids,
    objects,
    guarded_ix,
    guarded_ids,
    locked,
    partial_evidence=False,
):
    """Return the restored indices, their IDs and the input evidence behind each change."""
    if not objects:
        return spatial_ix, spatial_ids, []
    native_codes = {label: int(k) for k, label in native_classes.items()}
    codes = {label: int(k) for k, label in refined_classes.items()}
    native_door, door, furniture = (
        native_codes["door"],
        codes["door"],
        codes["otherfurniture"],
    )
    n = len(native)
    old_door = set(base_inst[(base_sem == door) & (base_inst > 0)])
    owners = Counter(o["output_id"] for o in objects)
    proposals = np.zeros(len(tight), dtype="i4")
    proposals[spatial_ix] = spatial_ids
    result = proposals.copy() if locked else np.zeros_like(proposals)
    if not locked:
        result[guarded_ix] = guarded_ids
    poses, up = estimated_poses(trajectory)
    if up is None:
        take = np.flatnonzero(result)
        return take, result[take], []
    xyz = coordinates(tight)
    by_id = {r["instance_id"]: r for r in records}
    candidates = {}
    audit = []
    for obj in objects:
        owner, tag = obj["native_id"], obj["output_id"]
        if tag in old_door or owners[tag] != 1 or obj["mode"] != "lost_panel":
            continue
        mask = (native["instance_id"] == owner) & (native["semantic_id"] == native_door)
        ix = np.flatnonzero(mask & (proposals[:n] == tag))
        if len(ix) < 120:
            continue
        parent_ids = base_inst[ix[base_sem[ix] == furniture]]
        votes = Counter(int(k) for k in parent_ids if k > 0)
        parent = None
        if votes:
            donor, hits = votes.most_common(1)[0]
            if hits >= 0.72 * len(ix):
                parent = donor
        name = by_id[owner]
        boxes, terms = leaf_views(name, native_door)
        candidates[tag] = {
            "tag": tag,
            "record": name,
            "obj": obj,
            "ix": ix,
            "xyz": xyz[ix],
            "total": int(mask.sum()),
            "parent": parent,
            "views": boxes,
            "named": terms,
        }
    mates = {tag: [] for tag in candidates}
    for a, b in combinations(candidates.values(), 2):
        if shared_opening(a, b, up):
            mates[a["tag"]].append(b["tag"])
            mates[b["tag"]].append(a["tag"])
    paired = set()
    for first, partners in mates.items():
        if len(partners) != 1 or first in paired:
            continue
        second = partners[0]
        if len(mates[second]) != 1:
            continue
        a, b = candidates[first], candidates[second]
        # Prefer the ID retained by the stronger identity check. Tie break by observed native support.
        tags = (first, second)
        canonical = max(
            tags,
            key=lambda k: (
                np.count_nonzero(guarded_ids == k),
                len(candidates[k]["ix"]),
                -k,
            ),
        )
        local = np.isin(spatial_ids, tags)
        result[spatial_ix[local]] = canonical
        paired.update(tags)
        audit.append(
            {
                "action": "paired_leaves",
                "native_ids": [a["obj"]["native_id"], b["obj"]["native_id"]],
                "previous_ids": list(tags),
                "assigned_id": canonical,
                "parent_instance": a["parent"],
                "shared_views": len(a["views"].keys() & b["views"].keys()),
            }
        )
    # An incomplete scan can show nearly all of a reconstructed panel while spanning little absolute height.
    # Require most of its native surface to survive and be directly seen in the accepted views.
    sensor = None
    try:
        for tag, c in candidates.items():
            if locked or tag in paired or np.any(result[c["ix"]]):
                continue
            o = c["obj"]
            almost_complete = (
                len(c["ix"]) >= 0.75 * c["total"]
                and o["frames"] >= 12
                and o["positive_share"] >= 0.88
            )
            if not almost_complete and not partial_evidence:
                continue
            if sensor is None:
                sensor = Sensor(sensor_path)
            support = select_crops(c["record"], native_door)
            direct = measured_witness(c["xyz"], support[2], poses, sensor)
            limits = {
                **POLICY,
                "panel_min_direct_share": 0.85,
                "panel_min_height_m": 0.4,
                "panel_min_width_m": 0.28,
                "panel_min_axis_share": 0.6,
            }
            ok, _, detail = (
                new_panel(c["xyz"], direct, c["total"], up, o, limits)
                if almost_complete
                else (False, None, {})
            )
            action = "observed_partial_panel"
            if not ok and partial_evidence:
                ok, detail = credible_partial(c, direct, up, native_door)
                action = "consistent_partial_patch"
            if ok:
                result[spatial_ix[spatial_ids == tag]] = tag
                audit.append(
                    dict(
                        action=action,
                        native_id=o["native_id"],
                        assigned_id=tag,
                        **detail,
                    )
                )
    finally:
        if sensor is not None:
            sensor.close()
    kept = np.flatnonzero(result)
    return kept, result[kept], audit
