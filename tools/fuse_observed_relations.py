"""Build an optional depth-observed graph for open maps, keeping physical IDs intact."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData

from heavy_rgbd_camera import select_views, voxel_grid
from observed_color_guard import coordinates
from render_observed_camera import AlignedSensor, digest
from retain_witnessed_doors import estimated_poses
from surface_graph import grouped_mode
from view_consensus import visible

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_pipeline.graph_regions import attach, overlay
from pose_pipeline.near_evidence import annotate_near
from pose_pipeline.observed_floor_region import add_observed_floor
from pose_pipeline.observed_scene import floor_up
from pose_pipeline.scene_graph import build_graph
from pose_pipeline.view_relations import add_measured_parts, surface_relations


def read(path):
    return json.loads(path.read_bytes())


def checked(root, item, sha=None):
    p = (root / item).resolve()
    if sha and digest(p) != sha:
        raise ValueError(f"Input checksum differs for {p.name}")
    return p


def surface_views(v, registered, branches, cam, frames, owners, floor):
    """Build the same 4 cm visible-cell representation used by the CPU RGB-D review."""
    xyz, rgb, iv, centers, colors, counts = voxel_grid(v)
    mode, n = grouped_mode(iv, owners, len(counts))
    mode[n < 0.7 * counts] = 0
    measured_floor = (
        np.bincount(iv[floor & (owners == 0)], minlength=len(counts)) >= 0.7 * counts
    )
    deviation = np.linalg.norm(xyz - centers[iv], axis=1) + 0.00028 * np.abs(
        rgb.astype("f4") - colors[iv]
    ).mean(axis=1)
    reps = []
    for lo, hi, poses in branches:
        sub = iv[lo:hi]
        order = np.lexsort((deviation[lo:hi], sub))
        reps.append((lo + order[np.r_[True, sub[order][1:] != sub[order][:-1]]], poses))
    rays, floors = [], []
    for f in sorted(frames):
        dep = cam.depth(f)
        image = cam.color(f).reshape(-1, 3)
        cells = []
        for ids, poses in reps:
            if f in poses:
                ix, _ = visible(registered[ids], poses[f], cam, dep, image, rgb[ids], 0)
                cells.append(iv[ids[ix]])
        active = np.unique(np.concatenate(cells))
        pos = next(poses[f][:3, 3] for _, poses in reps if f in poses)
        rays.append((f, pos, centers[active], mode[active]))
        floors.append((f, pos, centers[active[measured_floor[active]]]))
    return rays, floors


def paired_parts(spec, map_sha, branches):
    data = read(spec)
    if data.get("map_sha256") != map_sha:
        raise ValueError("Measured parts belong to a different physical map")
    for layer in data["layers"]:
        root = spec.resolve().parent
        names = read(checked(root, layer["classes"], layer["classes_sha256"]))
        points = PlyData.read(checked(root, layer["ply"], layer["ply_sha256"]))[
            "vertex"
        ].data
        for r in points:
            error = float(r["witness_depth_error"])
            if int(r["views"]) < 2 or not 0 <= error <= 0.04:
                continue
            branch = int(r["branch"])
            if branch < 0 or branch >= len(branches):
                raise ValueError("Unknown measurement camera branch")
            stream = branches[branch][2]
            f, g = int(r["source_frame"]), int(r["witness_frame"])
            if f not in stream or g not in stream:
                raise ValueError("A measured part is missing its camera pose")
            yield {
                "owner": int(r["instance_id"]),
                "part": names[str(r["surface_semantic_id"])],
                "whole": names[str(r["object_name_id"])],
                "point": [float(r[k]) for k in "xyz"],
                "source_frame": f,
                "witness_frame": g,
                "source_center": stream[f][:3, 3],
                "witness_center": stream[g][:3, 3],
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        required=True,
        type=Path,
        help="CPU scene manifest including map, classes, sensor and trajectory",
    )
    p.add_argument(
        "--base-map", type=Path, help="reviewed PLY in original vertex order"
    )
    p.add_argument(
        "--base-graph",
        type=Path,
        help="existing graph whose provenance matches the map",
    )
    p.add_argument(
        "--regions", type=Path, help="optional map-bound measured region archive"
    )
    p.add_argument(
        "--parts",
        type=Path,
        help="optional map-bound list of measured part PLY/vocabulary pairs",
    )
    p.add_argument(
        "--frames", type=Path, help="camera IDs or saved heavy RGB-D frame manifest"
    )
    p.add_argument("--max-views", type=int, default=36)
    p.add_argument("--world-up", nargs=3, type=float)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = read(args.inputs)
    root = args.inputs.resolve().parent

    def path(key):
        return checked(root, cfg[key], cfg.get("sha256", {}).get(key))

    if not 1 <= args.max_views <= 1000:
        raise ValueError("max-views must be between 1 and 1000")
    map_path = args.base_map or path("map")
    map_sha = digest(map_path)
    classes = read(path("classes"))
    v = PlyData.read(map_path)["vertex"].data
    if not len(v):
        raise ValueError("An observed graph needs mapped points")
    if args.base_map:
        origin = path("map")
        if origin.resolve() != map_path.resolve():
            ref = PlyData.read(origin)["vertex"].data
            if len(ref) != len(v) or any(
                not np.array_equal(ref[k], v[k])
                for k in ("x", "y", "z", "red", "green", "blue")
            ):
                raise ValueError(
                    "Reviewed map geometry, colors or vertex order differ from the sensor manifest"
                )
            del ref
    xyz = coordinates(v)
    registered = xyz.copy()
    cut = int(cfg.get("primary_vertices", len(v)))
    if not 0 < cut <= len(v):
        raise ValueError("Invalid primary vertex count")
    if "registered_primary_map" in cfg:
        primary = PlyData.read(path("registered_primary_map"))["vertex"].data
        if len(primary) != cut or any(
            not np.array_equal(primary[k], v[k][:cut]) for k in ("red", "green", "blue")
        ):
            raise ValueError("Primary registration differs in vertex order")
        registered[:cut] = coordinates(primary)
    primary_path = path("primary_trajectory")
    branches = [(0, cut, estimated_poses(primary_path)[0])]
    if cut < len(v) and "secondary_trajectory" in cfg:
        branches.append((cut, len(v), estimated_poses(path("secondary_trajectory"))[0]))
    poses = {}
    for _, _, stream in reversed(branches):
        poses.update(stream)
    excluded = set(cfg.get("excluded_frames", []))
    if args.frames:
        data = read(args.frames)
        rows = data["frames"] if isinstance(data, dict) else data
        frames = [int(r["frame"] if isinstance(r, dict) else r) for r in rows]
    else:
        frames = select_views(poses, set(poses) - excluded, args.max_views)
    if (
        not frames
        or len(frames) != len(set(frames))
        or set(frames) - set(poses)
        or set(frames) & excluded
    ):
        raise ValueError("Expected unique, registered, eligible frame IDs")
    sem, own, records = v["semantic_id"], v["instance_id"], {}
    if args.regions:
        sem, own, classes, records = overlay(args.regions, sem, own, classes, map_sha)
    if args.base_graph:
        graph = read(args.base_graph)
        if graph.get("provenance", {}).get("map_sha256") != map_sha:
            raise ValueError("The base graph belongs to a different map")
        expected_classes = graph["provenance"].get("classes_sha256")
        if expected_classes and expected_classes != digest(path("classes")):
            raise ValueError("The class table differs from the base graph")
        if "surface_relation_observations" in graph or any(
            n.get("endpoint_kind") == "observed_part" for n in graph["nodes"]
        ):
            raise ValueError("Use the original graph as the starting point for replay")
        expected_regions = graph["provenance"].get("graph_regions_sha256")
        if expected_regions and (
            args.regions is None or digest(args.regions) != expected_regions
        ):
            raise ValueError("The region archive differs from the base graph")
        attached = {
            n["instance_id"]
            for n in graph["nodes"]
            if n.get("endpoint_kind") == "observation_region"
        }
        if attached != set(records):
            raise ValueError("Supply the base graph's map-bound observation regions")
        if args.world_up is not None:
            raise ValueError("The base graph already specifies its vertical frame")
    else:
        up = args.world_up
        trajectory = (
            path("secondary_trajectory")
            if "registered_primary_map" in cfg and len(branches) > 1
            else primary_path
        )
        if up is None and ("registered_primary_map" not in cfg or len(branches) > 1):
            up, _ = floor_up(xyz, v["semantic_id"], classes, read(trajectory)["poses"])
        graph = build_graph(xyz, sem, own, classes, world_up=up)
        attach(graph, records, int(np.count_nonzero(v["instance_id"] == 0)))
        graph["provenance"] = {
            "map_sha256": map_sha,
            "classes_sha256": digest(path("classes")),
        }
    floor = np.isin(
        v["semantic_id"],
        [int(i) for i, word in classes.items() if word.strip().casefold() == "floor"],
    )
    with closing(AlignedSensor(path("sensor"))) as cam:
        rays, floor_rays = surface_views(
            v, registered, branches, cam, frames, own, floor
        )
    graph = surface_relations(graph, rays)
    graph, _, _ = add_observed_floor(graph, xyz, own, floor, floor_rays)
    annotate_near(graph, xyz, own)
    if args.parts:
        graph = add_measured_parts(graph, paired_parts(args.parts, map_sha, branches))
    graph["surface_relation_observations"]["source"] = {
        "sensor_sha256": digest(path("sensor")),
        "primary_trajectory_sha256": digest(primary_path),
        "frame_ids": frames,
        "part_manifest_sha256": digest(args.parts) if args.parts else None,
        "region_sha256": digest(args.regions) if args.regions else None,
    }
    if len(branches) > 1:
        graph["surface_relation_observations"]["source"][
            "secondary_trajectory_sha256"
        ] = digest(path("secondary_trajectory"))
    payload = json.dumps(graph, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(payload)


if __name__ == "__main__":
    main()
