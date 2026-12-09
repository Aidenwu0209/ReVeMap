"""Interpret graph-only detections without changing the PLY instance namespace."""
import json
from pathlib import Path

import numpy as np


def overlay(path, semantic, instance, classes, map_sha, *, expected=None):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        index = z["index"]
        region_ids = z["region_id"]
    if meta.get("schema") != "revemap.graph_observation_regions.v1" or meta["map_sha256"] != map_sha:
        raise ValueError("Region archive belongs to a different map")
    if any(value and meta.get(key) != value for key, value in (expected or {}).items()):
        raise ValueError("Region observations differ from the published map evidence")
    if (index.ndim != 1 or region_ids.shape != index.shape or index.dtype.kind not in "iu" or
            region_ids.dtype.kind not in "iu" or np.any(index >= len(instance)) or np.any(index < 0) or
            np.any(index[1:] <= index[:-1]) or np.any(instance[index] != 0)):
        raise ValueError("Region indices must refer to unique unassigned map vertices")
    meta_by_id = {r["region_id"]: r for r in meta["regions"]}
    if len(meta_by_id) != len(meta["regions"]) or set(np.unique(region_ids)) != set(meta_by_id) or any(
            i <= 0 or not r["term"].strip() or len(set(r["frames"])) < 2 for i,r in meta_by_id.items()):
        raise ValueError("Graph regions require individually attributed multiview evidence")
    sem = semantic.astype(np.int64, copy=True)
    inst = instance.astype(np.int64, copy=True)
    classes = dict(classes)
    by_name = {v: int(k) for k,v in classes.items()}
    offset = int(instance.max(initial=0))
    next_label = max(map(int, classes)) + 1
    labels = np.zeros(len(meta_by_id) + 1, np.int32)
    if set(meta_by_id) != set(range(1, len(labels))):
        raise ValueError("Region identifiers must be contiguous")
    for rid,r in meta_by_id.items():
        term = r["term"]
        if term not in by_name:
            by_name[term] = next_label
            classes[str(next_label)] = term
            next_label += 1
        labels[rid] = by_name[term]
    sem[index] = labels[region_ids]
    inst[index] = region_ids + offset
    records = {offset + rid: r for rid,r in meta_by_id.items()}
    return sem, inst, classes, records


def attach(graph, records, unassigned):
    for node in graph["nodes"]:
        oid = node["instance_id"]
        rec = records.get(oid)
        node["endpoint_id"] = oid
        node["endpoint_kind"] = "observation_region" if rec else "map_instance"
        node["map_instance_id"] = None if rec else oid
        if rec:
            node["region_id"] = rec["region_id"]
            node["evidence_frames"] = rec["frames"]
            node["evidence"] = [{"source": "depth_registered_mask_intersections",
                                 "cell_size_m": .04, "map_gap_limit_m": .055,
                                 "occupied_cells": rec["occupied_cells"], "mean_mask_score": rec["mean_mask_score"]}]
    graph["graph_region_points"] = int(unassigned) - graph["unassigned_instance_points"]
    graph["unassigned_instance_points"] = graph["unknown_points"] = int(unassigned)
    return graph


def endpoint_ids(nodes):
    parts = [n["instance_id"] for n in nodes if n.get("endpoint_kind") == "observed_part"]
    return {**({"part_endpoint_ids": parts} if parts else {}), "endpoint_ids": [n["instance_id"] for n in nodes],
            "instance_ids": [n["instance_id"] for n in nodes if n.get("endpoint_kind", "map_instance") == "map_instance"],
            "region_ids": [n["region_id"] for n in nodes if n.get("endpoint_kind") == "observation_region"]}
