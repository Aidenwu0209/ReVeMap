"""Read only the evidence bound to the observed point map being queried."""
import json

import numpy as np

from .contracts import sha256_file


def floor_up(xyz, semantic, classes, poses):
    """Accept an observed floor plane only with broad support and cameras above it."""
    floor = [int(k) for k, label in classes.items() if label.strip().lower() == "floor"]
    points = np.asarray(xyz[np.isin(semantic, floor)], dtype=float)
    cameras = [np.asarray(p["T_world_camera_m"], float).reshape(4, 4) for p in poses if p.get("valid", True)]
    if len(points) < 50 or len(cameras) < 3:
        return None, {"source": "insufficient_floor_or_poses"}
    points = points[::max(1, len(points) // 5000)]
    cameras = np.asarray(cameras[::max(1, len(cameras) // 100)])
    centers = cameras[:, :3, 3]
    view_up = np.median(-cameras[:, :3, 1], axis=0)
    view_up /= max(np.linalg.norm(view_up), 1e-8)
    best = np.zeros(len(points), bool)
    generator = np.random.default_rng(17)
    for _ in range(80):
        a, b, c = points[generator.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        normal /= max(np.linalg.norm(normal), 1e-8)
        if abs(normal @ view_up) < .65:
            continue
        selected = np.abs((points - a) @ normal) <= .045
        if selected.sum() > best.sum():
            best = selected
    share = float(best.mean())
    audit = {"source": "measured_floor_and_estimated_cameras", "floor_inlier_share": share}
    if share < .20:
        from .patch_gravity import consensus_up
        return consensus_up(xyz, semantic, classes, cameras, audit)
    inliers = points[best]
    center = inliers.mean(axis=0)
    _, values, axes = np.linalg.svd(inliers - center, full_matrices=False)
    up = axes[-1] * (1 if axes[-1] @ view_up > 0 else -1)
    camera_above = float(np.mean((centers - center) @ up > .15))
    audit.update(camera_above_share=camera_above, secondary_floor_spread_m=float(values[1] / np.sqrt(len(inliers))))
    if camera_above < .8 or audit["secondary_floor_spread_m"] < .18:
        return None, audit
    if share < .55:
        camera_up = -cameras[:, :3, 1]
        view_agreement = float(np.mean(camera_up @ up >= .8))
        floor_cells = np.unique(np.floor(((inliers - center) @ axes[:2].T) / .25), axis=0)
        audit.update(camera_up_agreement=view_agreement, occupied_floor_patches=len(floor_cells))
        if view_agreement < .8 or camera_above < .9 or audit["secondary_floor_spread_m"] < .35 or len(floor_cells) < 20:
            return None, audit
        audit["source"] = "distributed_floor_patches_and_camera_orientation"
    return up, audit


def observed_evidence(directory, receipt, vertices, xyz, classes, world_up):
    outputs = receipt["outputs"]
    checked = {}
    def checked_file(name):
        path = directory / name
        if name not in outputs or not path.is_file() or sha256_file(path) != outputs[name]:
            raise ValueError("observed map evidence digest mismatch: " + name)
        checked[name] = outputs[name]
        return path
    for name in ("map_labeled.ply", "classes.json"):
        checked_file(name)
    audit = {"source": "explicit" if world_up is not None else "unavailable"}
    trajectory = "observations/primary_trajectory.json"
    if trajectory in outputs and (directory / trajectory).is_file():
        pose_file = checked_file(trajectory)
        if world_up is None:
            poses = json.loads(pose_file.read_bytes())["poses"]
            world_up, audit = floor_up(xyz, vertices["semantic_id"], classes, poses)
    elif world_up is None and trajectory in outputs:
        audit["missing_file"] = trajectory
    names = []
    name_file = (checked_file("grounded_names.json") if "grounded_names.json" in outputs
                 and (directory / "grounded_names.json").is_file() else None)
    if "grounded_name_id" in vertices.dtype.names and name_file is not None:
        records = {int(r["id"]): r for r in json.loads(name_file.read_bytes())}
        grouped, counts = np.unique(np.column_stack((vertices["instance_id"], vertices["grounded_name_id"])),
                                    axis=0, return_counts=True)
        candidates = {}
        for (oid, code), count in zip(grouped, counts):
            if oid > 0:
                candidates.setdefault(int(oid), []).append((int(count), int(code)))
        for oid, rows in candidates.items():
            total = sum(count for count, _ in rows)
            for count, code in rows:
                if code and count > total / 2:
                    item = records[code]
                    frames = sorted({int(w["frame_id"]) for w in item["witnesses"]})
                    names.append({"instance_id": oid, "vlm_name": item["term"], "support_frames": frames})
    return world_up, audit, names, checked
