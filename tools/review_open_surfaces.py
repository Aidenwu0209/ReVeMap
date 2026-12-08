"""Review geometry, RGB-D continuity and cached explicit names for both primary instance policies."""

import numpy as np
from camera_label_guard import checked_candidates, semantic_support
from surface_graph import surface_proposals
from surface_view_check import consistent_updates, fresh_votes


def review_open_surfaces(
    vertices,
    registered,
    branches,
    classes,
    native,
    sensor,
    masks,
    native_rows,
    open_rows,
    reserved,
    submitted,
    baseline,
    mode,
):
    """Return a sparse update relative to the CLI input, together with the actual RGB-D frames used."""
    if mode not in {"conservative", "expanded"}:
        raise ValueError("Unknown surface review mode")
    current = vertices.copy()
    index, word, owner = baseline
    current["semantic_id"][index] = word
    current["display_semantic_id"][index] = word
    current["instance_id"][index] = owner
    geometry = surface_proposals(current, classes, native.values(), branches[0][1])
    yes, no, seen, frames = fresh_votes(
        current,
        registered,
        branches,
        sensor,
        set(reserved) | set(submitted) | set(open_rows),
        classes,
        geometry,
    )
    proposals = consistent_updates(current, classes, geometry, yes, no)
    rows, proposed, _ = proposals
    votes = semantic_support(
        current,
        registered,
        branches,
        classes,
        native,
        sensor,
        masks,
        native_rows,
        open_rows,
        reserved,
        rows,
        proposed,
    )
    selection = np.searchsorted(geometry[0], rows)
    accepted, new_word, new_owner = checked_candidates(
        current,
        classes,
        proposals,
        votes,
        yes[selection],
        no[selection],
        mode == "conservative",
    )
    details = {
        "mode": mode,
        "surface_candidates": len(geometry[0]),
        "seen_in_raw_views": int((seen > 0).sum()),
        "raw_frames_by_branch": frames,
        "accepted": len(accepted),
        "words_changed": int((current["semantic_id"][accepted] != new_word).sum()),
        "owners_filled": int((current["instance_id"][accepted] != new_owner).sum()),
    }
    current["semantic_id"][accepted] = new_word
    current["instance_id"][accepted] = new_owner
    final = np.flatnonzero(
        (current["semantic_id"] != vertices["semantic_id"])
        | (current["instance_id"] != vertices["instance_id"])
    )
    return final, current["semantic_id"][final], current["instance_id"][final], details
