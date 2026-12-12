"""Add graph-only support and lookup evidence to a published 3D graph.

Run with graph.json map_labeled.ply classes.json OUTPUT [--regions graph_regions.npz]
[--multi-hypothesis]. The latter checks near edges on a second surface estimate.
The original IDs and names never change. For a selected unassigned point, a
consumer may use index and ids in lookup.npz to check possible graph endpoints.
These are suggestions for spatial queries, never a map label or a confidence.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from contact_consensus import endpoint_halo, refine_support
from plyfile import PlyData
from pose_pipeline.contracts import sha256_file
from pose_pipeline.graph_regions import overlay


def run(graph_path, cloud, classes_path, out, *, regions=None, multi_hypothesis=False):
    if out.exists():
        raise FileExistsError(out)
    graph = json.loads(graph_path.read_bytes())
    binding = graph["provenance"]
    map_sha = sha256_file(cloud)
    if binding["map_sha256"] != map_sha or binding["classes_sha256"] != sha256_file(
        classes_path
    ):
        raise ValueError("Incompatible graph, map or vocabulary")
    if binding.get("graph_regions_sha256") != (
        sha256_file(regions) if regions else None
    ):
        raise ValueError("The graph requires its original region index")
    v = PlyData.read(cloud, mmap="r")["vertex"].data
    xyz = np.column_stack([v[k] for k in "xyz"])
    ids = v["instance_id"]
    if regions:
        _, ids, _, _ = overlay(
            regions,
            v["semantic_id"],
            ids,
            json.loads(classes_path.read_bytes()),
            map_sha,
        )
    lookup = {x["instance_id"] for x in graph["nodes"]}
    index, hint = endpoint_halo(xyz, ids)
    valid = np.isin(hint, list(lookup))
    result = refine_support(graph, xyz, ids)
    support_count = len(result["edges"]) - len(graph["edges"])
    if multi_hypothesis:
        from contact_hypotheses import corroborate_near

        result = corroborate_near(result, xyz, ids)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as root:
        d = Path(root) / "relations"
        d.mkdir()
        np.savez_compressed(
            d / "lookup.npz", index=index[valid], ids=hint[valid], map_sha256=map_sha
        )
        result["contact_review"] = {
            "lookup_sha256": sha256_file(d / "lookup.npz"),
            "input_graph_sha256": sha256_file(graph_path),
            "suggestions": int(valid.sum()),
            "new_edges": support_count,
        }
        (d / "graph.json").write_text(
            json.dumps(result, allow_nan=False, indent=2), encoding="utf8"
        )
        d.rename(out)
    return result["contact_review"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("graph", "map", "classes", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--regions", type=Path)
    p.add_argument("--multi-hypothesis", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            run(
                args.graph,
                args.map,
                args.classes,
                args.output,
                regions=args.regions,
                multi_hypothesis=args.multi_hypothesis,
            )
        )
    )
