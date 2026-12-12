"""Compose graph labels, physical clusters and local repairs in the same vertex order."""

import numpy as np
from joint_scene_inference import choose_terms, infer_graph
from local_surface_segments import refine
from scene_partition import build_scene_graph, select_partition


def review(
    v,
    classes,
    n,
    data,
    cameras,
    separate,
    mask_votes,
    *,
    cluster="supported",
    policy="coherent",
    local=True,
    assign=True,
    steps=4,
):
    if not 0 < n <= len(v) or len(data["inverse"]) != n:
        raise ValueError("Different measured geometry")
    w = v["semantic_id"]
    i = v["instance_id"]
    rows, apart, info = build_scene_graph(
        v[:n], classes, data, **cameras, separate=separate
    )
    ids, merges = (
        select_partition(v, rows, apart, cluster) if cluster else (i.copy(), [])
    )
    ev = infer_graph(v[:n], classes, data, steps=steps)
    words = w.copy()
    if policy:
        words[:n] = choose_terms(w[:n], ev, policy)
    info.update(
        merges=merges, candidate_edges=len(rows), graph_edits=int((words != w).sum())
    )
    if local:
        fresh = {k: data["fresh_" + k] for k in ("votes", "term", "share")}
        layers = {
            "grid": {"inverse": data["inverse"]},
            "plane": data["floor_plane"] | data["wall_plane"],
            "masks": mask_votes,
            "fresh": fresh,
        }
        z = refine(v[:n], classes, edge_inputs=layers, assign_foreground=assign)
        j = z["index"]
        proposed = z["semantic_id"]
        to = z["instance_id"].copy()
        for term, src, dst in merges:
            to[(proposed == term) & (to == src)] = dst
        if np.any(i[j] > 0) or np.any(v["grounded_name_id"][j] > 0):
            raise ValueError("Local overwrite")
        if np.any(words[j] != w[j]):
            raise ValueError("Graph and surface edits overlap")
        ids[j] = to
        words[j] = proposed
        info["local_edits"] = len(j)
    if not np.isin(np.unique(ids), np.unique(i)).all():
        raise ValueError("Unexpected owner")
    if np.any((v["grounded_name_id"] > 0) & ((ids != i) | (words != w))):
        raise ValueError("Changed a protected observation")
    if not np.array_equal(np.unique(words), np.unique(w)):
        raise ValueError("Changed vocabulary")
    return words, ids, info
