"""Remove TSDF surface cells repeatedly observed in free space by registered depth cameras."""

from __future__ import annotations

from collections import Counter

import numpy as np


def surface_visibility(points, frames, read_rgbd, depth_scale, depth_limit):
    """Return one keep flag per input point using only the supplied fusion frames.

    A stable depth image can contradict a predicted surface in front of it.
    A foreground measurement occluding the prediction contributes no negative vote.
    """
    import cv2
    from scipy.spatial import cKDTree

    if not frames:
        raise ValueError("Visibility filtering requires at least one registered frame")
    xyz = np.asarray(points, dtype=np.float32)
    if not len(xyz):
        return np.empty(0, dtype=bool), {}
    cell = np.floor(xyz / 0.03).astype(np.int32)
    _, first, inverse = np.unique(cell, axis=0, return_index=True, return_inverse=True)
    xyz = xyz[first]
    inverse = inverse.reshape(-1)
    tree = cKDTree(xyz)
    positive = np.zeros(len(xyz), dtype=np.uint32)
    free = np.zeros_like(positive)
    # Separated source frames reduce repeated votes from near-identical exposures.
    witnesses = list(range(0, len(frames), 6))
    if witnesses[-1] != len(frames) - 1:
        witnesses.append(len(frames) - 1)
    observations = Counter()
    for i in witnesses:
        frame, pose = frames[i]
        _, raw_depth, (fx, fy, cx, cy) = read_rgbd(frame)
        height, width = raw_depth.shape
        radius = depth_limit * np.sqrt(
            1 + (max(cx, width - cx) / fx) ** 2 + (max(cy, height - cy) / fy) ** 2
        )
        center = pose.t_world_camera[:3, 3]
        ids = np.asarray(tree.query_ball_point(center, radius), dtype=np.intp)
        local = (xyz[ids] - center) @ pose.t_world_camera[:3, :3]
        valid = (local[:, 2] > 0.25) & (local[:, 2] < depth_limit)
        ids, local = ids[valid], local[valid]
        z = local[:, 2]
        u = np.rint(fx * local[:, 0] / z + cx).astype(np.intp)
        v = np.rint(fy * local[:, 1] / z + cy).astype(np.intp)
        inside = (u >= 1) & (v >= 1) & (u < width - 1) & (v < height - 1)
        ids, z, u, v = ids[inside], z[inside], u[inside], v[inside]
        low = cv2.erode(raw_depth, np.ones((3, 3), np.uint8))[v, u] / depth_scale
        high = cv2.dilate(raw_depth, np.ones((3, 3), np.uint8))[v, u] / depth_scale
        stable = (low > 0.25) & (high < depth_limit) & (high - low < 0.08)
        measured = raw_depth[v[stable], u[stable]] / depth_scale
        ids, z = ids[stable], z[stable]
        residual = measured - z
        good = ids[np.abs(residual) <= 0.045 + 0.005 * z]
        contradicted = ids[residual > 0.11 + 0.008 * z]
        positive[good] += 1
        free[contradicted] += 1
        observations.update(support=len(good), free_space=len(contradicted))
    remove = (free >= 3) & (free > positive)
    return ~remove[inverse], {
        "rule": "repeated_free_space_v1",
        "witness_frame_ids": [int(frames[i][0].frame_id) for i in witnesses],
        "voxel_m": 0.03,
        "cells": len(xyz),
        "removed_cells": int(remove.sum()),
        "votes": dict(observations),
    }


def add_command(commands):
    from pathlib import Path

    parser = commands.add_parser(
        "filter-rgbd-surface",
        help="verify reconstructed surfaces against registered RGB-D views",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run",
        "--session",
        type=Path,
        help="completed run-rgbd folder, semantic pipeline or GUI session",
    )
    source.add_argument(
        "--manifest", type=Path, help="registered RGB-D manifest for explicit inputs"
    )
    parser.add_argument(
        "--trajectory", type=Path, help="estimated trajectory for explicit inputs"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mesh",
        type=Path,
        help="existing mesh in the supplied trajectory's world frame",
    )
    parser.add_argument(
        "--map", type=Path, help="same-world point PLY with optional labels"
    )
    parser.add_argument(
        "--frame-ids",
        type=Path,
        help="JSON array of fusion frame IDs when the source mesh uses a subset",
    )
    parser.set_defaults(handler=run_command)


def run_command(args):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from reconstruction.rgbd_refusion import FullRefusionRequest, run_full_rgbd_refusion

    if args.output.exists():
        raise FileExistsError(args.output)
    binding = None
    if args.run:
        from reconstruction.surface_run import resolve_run

        if any((args.trajectory, args.mesh, args.map, args.frame_ids)):
            raise ValueError(
                "--run determines the trajectory, surfaces and fusion frames"
            )
        if args.output.resolve().is_relative_to(args.run.resolve()):
            raise ValueError(
                "Choose an output directory outside the completed source run"
            )
        args.manifest, args.trajectory, args.mesh, args.map, binding = resolve_run(
            args.run
        )
    elif not args.trajectory:
        raise ValueError("--manifest also requires --trajectory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mesh:
        return _filter_output(args, args.mesh, args.map, None, binding)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        selected = (
            tuple(json.loads(args.frame_ids.read_text())) if args.frame_ids else None
        )
        reconstruction = run_full_rgbd_refusion(
            FullRefusionRequest(
                args.manifest,
                args.trajectory,
                Path(tmp) / "fusion",
                selected,
                **(binding["fusion_parameters"] if binding else {}),
            )
        )
        info = {
            k: reconstruction[k]
            for k in (
                "integrated_frame_count",
                "mesh_sha256",
                "cloud_sha256",
                "voxel_length_m",
                "sdf_trunc_m",
                "depth_trunc_m",
            )
        }
        return _filter_output(
            args,
            Path(reconstruction["mesh"]),
            args.map or Path(reconstruction["cloud"]),
            info,
            binding,
        )


def _filter_output(args, mesh_path, cloud_path, refusion, binding):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import open3d as o3d

    from pose_pipeline.contracts import (
        bind_manifest_trajectory,
        load_manifest,
        load_trajectory,
        sha256_file,
    )
    from reconstruction.rgbd_refusion import _read_rgbd

    manifest = load_manifest(args.manifest)
    poses, payload = load_trajectory(args.trajectory)
    if (
        payload.get("gt_at_inference") is not False
        or payload.get("sequence_id") != manifest.sequence_id
    ):
        raise ValueError("Expected an estimated trajectory for the same RGB-D sequence")
    frames = bind_manifest_trajectory(manifest, poses, allow_manifest_superset=True)
    if args.frame_ids:
        ids = json.loads(args.frame_ids.read_text())
        selected = {f.frame_id: (f, p) for f, p in frames}
        if not ids or len(ids) != len(set(ids)) or any(i not in selected for i in ids):
            raise ValueError("Expected a nonempty unique subset of valid frame IDs")
        frames = [selected[i] for i in ids]
    frames.sort(key=lambda pair: pair[0].timestamp_us)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():
        raise ValueError("Expected a TSDF mesh with triangles")
    vertices = np.asarray(mesh.vertices)
    count = len(vertices)
    points = vertices
    if cloud_path:
        from plyfile import PlyData, PlyElement

        cloud = PlyData.read(cloud_path)
        if len(cloud.elements) != 1 or cloud.elements[0].name != "vertex":
            raise ValueError("--map expects a point-only PLY")
        records = cloud["vertex"].data
        points = np.vstack([vertices, np.column_stack([records[k] for k in "xyz"])])
    if not np.isfinite(points).all():
        raise ValueError("Expected finite surface coordinates")
    keep, vote = surface_visibility(
        points, frames, _read_rgbd, manifest.depth_scale, 4.5
    )
    mesh.remove_vertices_by_mask(~keep[:count])
    if not mesh.has_triangles():
        raise ValueError("Visibility evidence removed all triangles")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        output = Path(tmp) / "surface"
        output.mkdir()
        if not o3d.io.write_triangle_mesh(str(output / "mesh.ply"), mesh):
            raise OSError("Could not write the filtered mesh")
        arrays = {"mesh_keep": keep[:count]}
        if cloud_path:
            arrays["map_keep"] = keep[count:]
            vertex = PlyElement.describe(records[keep[count:]], "vertex")
            PlyData(
                [vertex],
                text=cloud.text,
                byte_order=cloud.byte_order,
                comments=cloud.comments,
                obj_info=cloud.obj_info,
            ).write(output / "map_labeled.ply")
        np.savez_compressed(output / "keep.npz", **arrays)
        paths = {
            "mesh": mesh_path,
            "map": cloud_path,
            "manifest": args.manifest,
            "trajectory": args.trajectory,
            "frame_ids": args.frame_ids,
        }
        if binding and binding["classes"]:
            from shutil import copyfile

            classes = Path(binding["classes"])
            copyfile(classes, output / "classes.json")
            paths["classes"] = classes
        inputs = {k: sha256_file(v) for k, v in paths.items() if v}
        if (
            "classes" in inputs
            and sha256_file(output / "classes.json") != inputs["classes"]
        ):
            raise ValueError("Class vocabulary changed during filtering")
        receipt = {
            "inputs": inputs,
            "GT_used": False,
            "available_frames": len(frames),
            "input_vertices": count,
            "output_vertices": len(mesh.vertices),
            "input_map_points": len(points) - count,
            "output_map_points": int(keep[count:].sum()),
            "max_depth_m": 4.5,
            "visibility": vote,
            "outputs": {f.name: sha256_file(f) for f in sorted(output.iterdir())},
        }
        if refusion:
            receipt["refusion"] = refusion
        if binding:
            from reconstruction.surface_run import verify_run

            verify_run(binding, inputs)
            receipt["source_run"] = binding
        (output / "result.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False)
        )
        output.rename(args.output)
    print(json.dumps({"output": str(args.output), "vertices": len(mesh.vertices)}))
