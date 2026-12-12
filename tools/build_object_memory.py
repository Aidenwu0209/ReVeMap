"""Chronological RGB-D evidence for a free-text query. Does not use the completed map."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from discover_scene_objects import digest, read
from render_observed_camera import AlignedSensor
from observation_identity import (
    attach_metric_depth,
    match_measured_regions,
    match_clipped_regions,
    compare_appearance,
    describe_frame,
    describe_region,
    match_regions,
    projected_depth_uncertainty,
)

try:
    from revemap.temporal_memory import SCHEMA
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from revemap.temporal_memory import SCHEMA


def unproject(uv, z, k):
    return np.c_[
        (uv[:, 0] - k[0, 2]) * z / k[0, 0], (uv[:, 1] - k[1, 2]) * z / k[1, 1], z
    ]


def solve_motion(uv, nxt, image_depth, k):
    xy = np.rint(uv).astype(int)
    height, width = image_depth.shape
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    uv, xy, nxt = uv[valid], xy[valid], nxt[valid]
    depth = image_depth[xy[:, 1], xy[:, 0]] * 0.001
    keep = (depth > 0.2) & (depth < 8)
    if keep.sum() < 12:
        return None
    pts = unproject(uv[keep], depth[keep], k)
    ok, rot, trans, inliers = cv2.solvePnPRansac(
        pts,
        nxt[keep],
        k,
        None,
        iterationsCount=120,
        reprojectionError=2.5,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < max(12, 0.45 * len(pts)):
        return None
    if min(np.ptp(uv[keep][inliers.ravel()], axis=0)) < 34:
        return None
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rot)[0]
    pose[:3, 3] = trans.ravel()
    return np.linalg.inv(pose)


def advance_pose(prev, cur, prev_depth, curr_depth, k, sift):
    """Use only adjacent measured frames; start a new local space if this link fails."""
    uv = cv2.goodFeaturesToTrack(prev, 440, 0.012, 7)
    if uv is not None and len(uv) >= 12:
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, uv, None)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None)
        keep = (
            ok.ravel().astype(bool)
            & rev.ravel().astype(bool)
            & (np.linalg.norm(uv[:, 0] - back[:, 0], axis=1) < 1.2)
        )
        motion = solve_motion(uv[keep, 0], nxt[keep, 0], prev_depth, k)
        if motion is not None:
            return motion
    a, da = sift.detectAndCompute(prev, None)
    b, db = sift.detectAndCompute(cur, None)
    if da is None or db is None or min(len(da), len(db)) < 12:
        return None
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    pairs = [m for m, n in matches if m.distance < 0.7 * n.distance]
    if len(pairs) < 12:
        return None
    u = np.array([a[m.queryIdx].pt for m in pairs])
    v = np.array([b[m.trainIdx].pt for m in pairs])
    motion = solve_motion(u, v, prev_depth, k)
    if motion is not None:
        return motion
    back = solve_motion(v, u, curr_depth, k)
    return None if back is None else np.linalg.inv(back)


def unpack_detections(directory, record, sensor, depth, k, pose, gray, exposure):
    path = directory / record["file"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Observation mask changed for frame {record['frame_id']}")
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(z["shape"])
        if shape != sensor.color_shape or len(z["masks"]) != record["detections"]:
            raise ValueError("Observation mask shape/count mismatch")
        ordered = sorted(zip(z["scores"], z["masks"]), key=lambda v: -float(v[0]))
    dets = []
    occupied = np.zeros(shape, bool)
    for score, packed in ordered:
        mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape)
        ys, xs = np.nonzero(mask)
        if not len(xs) or occupied[ys, xs].mean() > 0.8:
            continue
        occupied[ys, xs] = True
        box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        if not sensor.aligned:
            mask = cv2.remap(mask, sensor.mx, sensor.my, cv2.INTER_NEAREST)
        region = describe_region(mask, exposure)
        sy, sx = np.nonzero(mask)
        grid_box = (
            None
            if not len(sx)
            else [int(sx.min()), int(sy.min()), int(sx.max() + 1), int(sy.max() + 1)]
        )
        # Boundary corners remain useful when a black or reflective surface has little depth.
        margin = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        marks = cv2.goodFeaturesToTrack(gray, 50, 0.006, 3, mask=margin)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
        y, x = np.nonzero(mask)
        mask_pixels = len(x)
        z = depth[y, x].astype(float) * 0.001
        valid = (z > 0.2) & (z < 8)
        det = {
            "bbox_xyxy": box,
            "grid_box": grid_box,
            "score": round(float(score), 5),
            "center": None,
            "region": region,
            "covariance": None,
            "span": 0.0,
            "features": marks,
            "depth_samples": int(valid.sum()),
            "coverage": round(float(valid.sum() / max(1, mask_pixels)), 3),
        }
        if valid.sum() >= max(12, 0.2 * mask_pixels):
            z = z[valid]
            d = np.median(z)
            near = abs(z - d) < max(0.06, 0.045 * d)
            if near.sum() >= max(12, 0.55 * len(z)):
                pts = unproject(np.c_[x[valid][near], y[valid][near]], z[near], k)
                ctr = np.median(pts, axis=0)
                det["center"] = pose[:3, :3] @ ctr + pose[:3, 3]
                det["covariance"] = projected_depth_uncertainty(pts, ctr, pose[:3, :3])
                det["span"] = float(
                    np.linalg.norm(
                        np.percentile(pts, 90, axis=0) - np.percentile(pts, 10, axis=0)
                    )
                )
        dets.append(det)
    return dets


def project(anchor, pose, k):
    cam = (anchor - pose[:3, 3]) @ pose[:3, :3]
    if cam[2] <= 0.05:
        return None
    return np.array(
        [
            cam[0] * k[0, 0] / cam[2] + k[0, 2],
            cam[1] * k[1, 1] / cam[2] + k[1, 2],
            cam[2],
        ]
    )


def associate(tracks, dets, pose, epoch, frame, k):
    """One-to-one association within a connected pose epoch. Never choose by name alone."""
    cost = np.full((len(tracks), len(dets)), 1e6)
    registered = {}
    cache = {}
    for i, tr in enumerate(tracks):
        last = tr["last"]
        for j, det in enumerate(dets):
            center, old = det["center"], tr["anchor"]
            if det["grid_box"] is None:
                continue
            box = np.array(det["grid_box"], float)
            mid = (box[:2] + box[2:]) / 2
            diag = max(8.0, np.linalg.norm(box[2:] - box[:2]))
            for past in reversed(tr.get("portraits", [])):
                if frame - past["frame"]["id"] > 100:
                    continue
                match = match_regions(past, det["region"], cache)
                if (
                    match is None
                    and len(dets) == 1
                    and not tr.get("coobserved", False)
                    and frame - past["frame"]["id"] <= 32
                ):
                    match = compare_appearance(past, det["region"])
                if match is not None and match[0] < cost[i, j]:
                    cost[i, j], registered[i, j] = match
                    if match[0] < 0.19:
                        break
            predicted = tr["corners"]
            if (
                frame - last["frame_id"] <= 12
                and predicted is not None
                and len(predicted) >= 5
            ):
                points = predicted[:, 0]
                inside = ((points >= box[:2]) & (points < box[2:])).all(axis=1).mean()
                cover = np.clip(
                    np.ptp(points, axis=0) / np.maximum(box[2:] - box[:2], 1), 0, 1
                )
                if inside >= 0.75 and min(cover) >= 0.18:
                    cost[i, j] = min(
                        cost[i, j],
                        0.22 + 0.3 * (1 - inside) + 0.15 * (1 - cover.mean()),
                    )
            if tr["epoch"] != epoch:
                continue
            if center is not None and old is not None:
                ray = project(old, pose, k)
                if ray is None:
                    continue
                delta = np.linalg.norm(center - old)
                gate = min(0.45, max(0.12, 0.45 * max(det["span"], tr["span"])))
                err = np.linalg.norm(ray[:2] - mid)
                covariance = det["covariance"] + tr["covariance"]
                distance = (center - old) @ np.linalg.solve(covariance, center - old)
                if distance <= 11.35 and delta < gate and err < max(12.0, 0.7 * diag):
                    cost[i, j] = min(
                        cost[i, j],
                        0.20 + 0.50 * delta / gate + 0.30 * err / max(12.0, 0.7 * diag),
                    )
            elif frame - last["frame_id"] <= 6 and tr["grid_box"] is not None:
                prevbox = np.array(tr["grid_box"], float)
                inter = np.maximum(
                    0,
                    np.minimum(box[2:], prevbox[2:]) - np.maximum(box[:2], prevbox[:2]),
                ).prod()
                area = (
                    (box[2:] - box[:2]).prod()
                    + (prevbox[2:] - prevbox[:2]).prod()
                    - inter
                )
                iou = inter / max(area, 1)
                if iou >= 0.65:
                    cost[i, j] = min(cost[i, j], 1 - iou)
    if not cost.size:
        return {}
    rows, cols = linear_sum_assignment(cost)
    matches = {}
    for i, j in zip(rows, cols):
        alternatives = np.r_[np.delete(cost[i], j), np.delete(cost[:, j], i)]
        margin = float(alternatives.min() - cost[i, j]) if len(alternatives) else 1e6
        if cost[i, j] < 1 and margin >= 0.08:
            matches[int(j)] = int(i)
            dets[j]["identity_evidence"] = dict(
                registered.get((i, j), {"method": "local_motion_or_depth"}),
                association_cost=round(float(cost[i, j]), 4),
                runner_up_margin=None if margin > 100 else round(margin, 4),
            )
    remaining = [j for j in range(len(dets)) if j not in matches]
    if remaining:
        used = set(matches.values())
        for j in remaining:
            for i, tr in enumerate(tracks):
                for past in reversed(tr.get("portraits", [])):
                    if frame - past["frame"]["id"] > 100:
                        continue
                    proposal = match_measured_regions(past, dets[j]["region"], cache)
                    if proposal is not None and proposal[0] < cost[i, j]:
                        cost[i, j], registered[i, j] = proposal
        for j in remaining:
            if not len(tracks):
                continue
            i = int(np.argmin(cost[:, j]))
            ev = registered.get((i, j), {})
            if i in used or ev.get("method") != "registered_rgbd_masks":
                continue
            alternatives = np.r_[np.delete(cost[i], j), np.delete(cost[:, j], i)]
            margin = (
                float(alternatives.min() - cost[i, j]) if len(alternatives) else 1e6
            )
            if margin >= 0.08:
                matches[j] = i
                used.add(i)
                dets[j]["identity_evidence"] = dict(
                    ev,
                    association_cost=round(float(cost[i, j]), 4),
                    runner_up_margin=None if margin > 100 else round(margin, 4),
                )
    # Only unmatched detections can acquire a track here. Competing matches
    # include already assigned tracks and detections, so one surface cannot
    # recruit a neighboring object by taking the next eligible track.
    unresolved = set(range(len(dets))) - matches.keys()
    if unresolved:
        proposals = {}
        for i, tr in enumerate(tracks):
            for past in reversed(tr.get("portraits", [])):
                if frame - past["frame"]["id"] > 10:
                    continue
                for j, det in enumerate(dets):
                    proposal = match_clipped_regions(past, det["region"])
                    if proposal is not None:
                        proposals.setdefault((i, j), proposal)
        track_counts = Counter(i for i, j in proposals)
        detection_counts = Counter(j for i, j in proposals)
        for (i, j), evidence in proposals.items():
            if j not in unresolved or i in matches.values():
                continue
            if track_counts[i] != 1 or detection_counts[j] != 1:
                continue
            matches[j] = i
            dets[j]["identity_evidence"] = evidence
    return matches


def follow_image_points(track, prev, cur, frame):
    points = track["corners"]
    if points is None:
        return
    if frame - track["last"]["frame_id"] > 12:
        track["corners"] = None
        return
    new, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, points, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(cur, prev, new, None)
    keep = (
        ok.ravel().astype(bool)
        & valid.ravel().astype(bool)
        & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.0)
    )
    retained = new[keep]
    track["corners"] = retained if len(retained) >= 5 else None


def absent_evidence(track, epoch, pose, k, depth, sampled):
    if track["epoch"] != epoch or track["anchor"] is None:
        return "position_unavailable", {}
    ray = project(track["anchor"], pose, k)
    if ray is None:
        return "outside_view", {"behind_camera": True}
    u, v, d = ray
    evidence = {
        "expected_xy_depth_grid": [round(float(u), 2), round(float(v), 2)],
        "expected_depth_m": round(float(d), 4),
    }
    h, w = depth.shape
    radius = max(3.0, k[0, 0] * 0.5 * track["span"] / d)
    if u < -radius or v < -radius or u >= w + radius or v >= h + radius:
        return "outside_view", evidence
    if not (3 <= u < w - 3 and 3 <= v < h - 3):
        return "partially_in_view", evidence
    x, y = round(u), round(v)
    window = depth[y - 2 : y + 3, x - 2 : x + 3].astype(float) * 0.001
    measured = window[(window > 0.2) & (window < 8)]
    if len(measured) < 15:
        return "depth_unavailable", evidence
    tolerance = max(0.13, 0.05 * d, 0.25 * track["span"])
    evidence.update(
        measured_p20_m=round(float(np.percentile(measured, 20)), 4),
        measured_p80_m=round(float(np.percentile(measured, 80)), 4),
        tolerance_m=round(float(tolerance), 4),
    )
    if np.percentile(measured, 80) < d - tolerance:
        return "possible_occlusion", evidence
    if np.percentile(measured, 20) > d + tolerance:
        return "depth_conflict", evidence
    return ("not_reobserved" if sampled else "detector_not_sampled"), evidence


def temporal_reason(tr, reason):
    tr["conflicts"] = tr["conflicts"] + 1 if reason == "depth_conflict" else 0
    if reason != "depth_conflict":
        return reason
    if tr["verified"] and tr["conflicts"] >= 2:
        tr["disputed"] = True
    return "position_conflict" if tr["disputed"] else "possible_depth_conflict"


def build(directory, sensor_path, scene, term, *, context=None, stop_frame=None,
          verify_revisits=False, graph_revisits=False, dense_revisits=False, layout_revisits=False,
          surface_recall=False, part_recall=False):
    observations = read(directory / "observations.json")
    if observations["query"] != term:
        raise ValueError("Query and observations differ")
    samples = {}
    for record in observations["frames"]:
        f = record["frame_id"]
        if type(f) is not int or f < 0 or f in samples:
            raise ValueError("Invalid or duplicated observation frame")
        samples[f] = record
    verifier = None
    parts = None
    if part_recall:
        from object_part_memory import PartMemory
        parts = PartMemory()
        surface_recall = True
    surface = None
    if surface_recall:
        from object_surface_memory import SurfaceRecall
        surface = SurfaceRecall()
        layout_revisits = True
    layout = None
    if layout_revisits:
        from observation_layout import LayoutVerifier, side_relations
        layout = LayoutVerifier()
        dense_revisits = True
    if verify_revisits or graph_revisits or dense_revisits:
        from observation_revisits import RevisitVerifier
        verifier = RevisitVerifier(neighborhoods=graph_revisits, dense=dense_revisits)
    tracks, events = [], []
    epoch, pose = 0, np.eye(4)
    previous_gray = previous_depth = None
    previous_time = None
    sift = cv2.SIFT_create(nfeatures=1400)
    with closing(AlignedSensor(sensor_path)) as sensor:
        if any(f >= len(sensor.offsets) for f in samples):
            raise ValueError("Observation beyond recording")
        end = (
            len(sensor.offsets) - 1
            if stop_frame is None
            else min(stop_frame, len(sensor.offsets) - 1)
        )
        k = sensor.k[:3, :3].astype(float)
        for f in range(end + 1):
            stamp = sensor.color_timestamps_us[f]
            timestamp = (
                stamp if previous_time is None or stamp > previous_time else None
            )
            previous_time = (
                stamp if previous_time is None else max(previous_time, stamp)
            )
            rgb = sensor.color(f)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            depth = sensor.depth(f)
            if previous_gray is not None:
                cv2.setRNGSeed(17)
                link = advance_pose(previous_gray, gray, previous_depth, depth, k, sift)
                for tr in tracks:
                    follow_image_points(tr, previous_gray, gray, f)
                if link is None:
                    epoch += 1
                    pose = np.eye(4)
                else:
                    pose = pose @ link
            previous_gray, previous_depth = gray, depth
            sampled = f in samples
            exposure = (
                describe_frame(gray, rgb, sift, f)
                if sampled and samples[f]["detections"]
                else None
            )
            if exposure is not None:
                exposure.update(pose=pose, epoch=epoch)
                attach_metric_depth(exposure, depth, k)
            dets = (
                unpack_detections(
                    directory, samples[f], sensor, depth, k, pose, gray, exposure
                )
                if sampled
                else []
            )
            matches = associate(tracks, dets, pose, epoch, f, k)
            updates, seen = [], set()
            for j, det in enumerate(dets):
                if j in matches:
                    i = matches[j]
                    tr = tracks[i]
                    association = (
                        "reobserved_after_conflict"
                        if tr.get("disputed")
                        else "reobserved"
                    )
                    if tr["epoch"] != epoch:
                        tr.update(
                            epoch=epoch,
                            anchor=None,
                            span=0.0,
                            first_pose=None,
                            covariance=None,
                            verified=False,
                        )
                else:
                    i = len(tracks)
                    tr = {
                        "epoch": epoch,
                        "anchor": None,
                        "span": 0.0,
                        "first_pose": None,
                        "covariance": None,
                        "portraits": [],
                        "verified": False,
                        "conflicts": 0,
                        "reason": None,
                    }
                    tracks.append(tr)
                    association = "new_observation"
                seen.add(i)
                center = det["center"]
                if center is not None:
                    if tr["first_pose"] is None:
                        tr["first_pose"] = pose[:3, 3].copy()
                    elif (
                        np.linalg.norm(pose[:3, 3] - tr["first_pose"]) >= 0.04
                        and tr["anchor"] is not None
                    ):
                        tr["verified"] = True
                    if tr["verified"] and tr["anchor"] is not None:
                        deviation = center - tr["anchor"]
                        check = deviation @ np.linalg.solve(
                            tr["covariance"] + det["covariance"], deviation
                        )
                        if check > 11.35:
                            tr["verified"] = False
                            tr["first_pose"] = pose[:3, 3].copy()
                    tr["anchor"], tr["span"], tr["covariance"] = (
                        center,
                        det["span"],
                        det["covariance"],
                    )
                last = {
                    "frame_id": f,
                    "timestamp_us": timestamp,
                    "bbox_xyxy": det["bbox_xyxy"],
                    "score": det["score"],
                    "depth_samples": det["depth_samples"],
                    "depth_coverage": det["coverage"],
                    "xyz_m": None if center is None else np.round(center, 4).tolist(),
                    "surface_covariance_m2": None
                    if center is None
                    else np.round(det["covariance"], 6).tolist(),
                    "coordinate_frame": None
                    if center is None
                    else f"rgbd_odometry_segment_{epoch}",
                }
                location = {
                    "status": "image_only"
                    if center is None
                    else (
                        "multiview_consistent"
                        if tr["verified"]
                        else "single_view_estimate"
                    ),
                    "coordinate_frame": last["coordinate_frame"],
                    "xyz_m": last["xyz_m"],
                }
                tr["coobserved"] = tr.get("coobserved", False) or len(dets) > 1
                if det["region"] is not None:
                    tr["portraits"] = (tr["portraits"] + [det["region"]])[-4:]
                tr.update(
                    last=last,
                    reason="observed",
                    conflicts=0,
                    disputed=False,
                    location=location,
                    corners=det["features"],
                    grid_box=det["grid_box"],
                )
                updates.append(
                    dict(
                        track_id=i + 1,
                        visibility="visible_now",
                        reason="observed",
                        association=association,
                        identity_evidence=det.get(
                            "identity_evidence", {"method": "new_observation"}
                        ),
                        last_seen=last,
                        location=location,
                    )
                )
            recalled = []
            partial = []
            tier_relations = []
            revisit_changes = []
            if verifier is not None and dets:
                observed = {u["track_id"] for u in updates}
                regions = {u["track_id"]: d["region"] for u, d in zip(updates, dets)
                           if d["region"] is not None}
                revisit_changes = verifier.update(f, gray, exposure, observed, regions)
                if layout is not None:
                    view = verifier.archive[-1] if regions else {"id": f, "regions": {}}
                    revisit_changes = layout.update(view, observed, revisit_changes)
                    tier_relations = side_relations(regions)
                    if surface is not None:
                        recalled = surface.update(view, observed, revisit_changes)
                    if parts is not None:
                        partial = parts.update(view, observed, revisit_changes, recalled)
            for i, tr in enumerate(tracks):
                if i in seen:
                    continue
                reason, evidence = absent_evidence(tr, epoch, pose, k, depth, sampled)
                evidence["measured_at_frame"] = f
                if reason == "possible_occlusion":
                    corners = tr["corners"]
                    height, width = gray.shape
                    follows = (
                        corners is not None
                        and len(corners) >= 7
                        and (
                            (corners[:, 0] >= 2)
                            & (corners[:, 0] < [width - 2, height - 2])
                        )
                        .all(axis=1)
                        .mean()
                        >= 0.8
                        and min(np.ptp(corners[:, 0], axis=0)) >= 7
                    )
                    if follows:
                        reason = "nearer_surface_with_image_features"
                        evidence["tracked_image_features"] = len(corners)
                    elif not tr["verified"] or f - tr["last"]["frame_id"] <= 8:
                        reason = "nearer_surface_unconfirmed"
                reason = temporal_reason(tr, reason)
                if reason != tr["reason"]:
                    tr["reason"] = reason
                    location = dict(tr["location"])
                    if tr["disputed"]:
                        location["status"] = "historical_disputed"
                    updates.append(
                        dict(
                            track_id=i + 1,
                            visibility="last_seen",
                            reason=reason,
                            association="historical",
                            geometric_evidence=evidence,
                            last_seen=tr["last"],
                            location=location,
                        )
                    )
            events.append(
                dict(
                    frame_id=f,
                    timestamp_us=timestamp,
                    sampled=sampled,
                    pose_segment=epoch,
                    updates=updates,
                )
            )
            if recalled:
                events[-1]["surface_recall"] = recalled
            if partial:
                events[-1]["part_recall"] = partial
            if tier_relations:
                events[-1]["same_tier_left_of"] = tier_relations
            if revisit_changes:
                events[-1]["revisits"] = revisit_changes
    return {
        "schema": SCHEMA,
        "scene": scene,
        "query": term,
        "context": context,
        "clock": "sensor_color_us",
        "coordinates": "local RGB-D odometry, metres, camera-to-local; each segment has a separate origin",
        "frames": events,
    }


def save(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        tmp = Path(f.name)
    tmp.replace(path)


def archive_images(directory, image_paths, *, output=None):
    """Copy only observed evidence images, retaining their original encoded bytes."""
    from PIL import Image

    images = []
    for row in read(directory / "observations.json")["frames"]:
        if not row["detections"]:
            continue
        f = row["frame_id"]
        source = Path(image_paths[f])
        if digest(source) != row["rgb_sha256"]:
            raise ValueError(f"Evidence image changed for frame {f}")
        with Image.open(source) as im:
            suffix = {"PNG": "png", "JPEG": "jpg"}[im.format]
            width, height = im.size
        rel = f"observations/{f:06d}.{suffix}"
        dest = (output or directory) / rel
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
        images.append(
            dict(
                frame_id=f,
                path=rel,
                sha256=row["rgb_sha256"],
                width=width,
                height=height,
            )
        )
    return images


def map_context(query, sensor, target, source=None):
    reference = source or target
    old_path = reference / "map_labeled.ply"
    old_receipt = read(reference / "result.json")
    original = query["observed_map_sha256"]
    sensor_sha = digest(sensor)
    if (
        sensor_sha != old_receipt["inputs"]["sensor"]
        or digest(old_path) != original
        or old_receipt["outputs"]["map_labeled.ply"] != original
    ):
        raise ValueError("Original recording, query and source map must agree")
    target_sha = original
    binding = None
    if source is not None:
        from plyfile import PlyData

        product = target / "result.json"
        if not product.exists():
            product = target / "receipt.json"
        seal = read(product)
        target_path = target / "map_labeled.ply"
        target_sha = digest(target_path)
        inputs = seal.get("inputs", {})
        if seal.get("outputs", {}).get("map_labeled.ply") != target_sha or (
            original not in inputs.values() and sensor_sha not in inputs.values()
        ):
            raise ValueError(
                "Target map receipt must bind the published bytes to this recording or original map"
            )
        if source.name != query["scene"] or target.name != query["scene"]:
            raise ValueError("The source and target must refer to the same recording")
        left = PlyData.read(old_path)["vertex"].data
        right = PlyData.read(target_path)["vertex"].data
        if len(left) != len(right) or not all(
            left[x].dtype == right[x].dtype and np.array_equal(left[x], right[x])
            for x in ("x", "y", "z", "red", "green", "blue")
        ):
            raise ValueError(
                "Target map changed measured XYZ/RGB or their row ordering"
            )
        binding = dict(
            original_map_sha256=original,
            source_receipt_sha256=digest(reference / "result.json"),
            target_receipt_sha256=digest(product),
            equal_xyz_rgb_vertices=len(left),
        )
    context = dict(
        sensor_sha256=sensor_sha,
        observed_map_sha256=target_sha,
        observation_sha256=query["observation_sha256"],
    )
    return context, binding


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-directory", type=Path, required=True)
    parser.add_argument("--sensor", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-map",
        type=Path,
        help="Original room for replay on a row-identical relabeled map",
    )
    parser.add_argument(
        "--capture-root", type=Path, help="Optional original RGB image directory"
    )
    parser.add_argument("--part-recall", action="store_true",
                        help="Locate verified older surfaces within mixed detections, including surface recall.")
    parser.add_argument("--surface-recall", action="store_true",
                        help="Recover undetected regions from two historical views and current depth.")
    parser.add_argument("--layout-revisits", action="store_true",
                        help="Verify sparse surfaces with earlier neighbours and record camera-relative left-of relations.")
    parser.add_argument("--dense-revisits", action="store_true",
                        help="Run graph verification plus a second RGB-D pass for split tracks.")
    parser.add_argument("--graph-revisits", action="store_true",
                        help="Also verify a returning object against two independently observed neighboring objects.")
    parser.add_argument("--verify-revisits", action="store_true",
                        help="Compare older RGB-D observations for independently verified prior tracks")
    args = parser.parse_args()
    receipt = read(args.query_directory / "result.json")
    if (
        digest(args.query_directory / "observations.json")
        != receipt["observation_sha256"]
    ):
        parser.error("Observation index does not match its receipt")
    context, binding = map_context(receipt, args.sensor, args.map, args.source_map)
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "result"
        dest.mkdir()
        timeline = build(
            args.query_directory,
            args.sensor,
            receipt["scene"],
            receipt["query"],
            context=context, verify_revisits=args.verify_revisits, graph_revisits=args.graph_revisits,
            dense_revisits=args.dense_revisits, layout_revisits=args.layout_revisits,
            surface_recall=args.surface_recall, part_recall=args.part_recall,
        )
        save(dest / "memory.json", timeline)
        images = []
        if args.capture_root:
            rows = read(args.query_directory / "observations.json")["frames"]
            paths = {}
            for row in rows:
                if row["detections"]:
                    f = row["frame_id"]
                    matches = [
                        p
                        for p in args.capture_root.glob(f"{f:06d}.*")
                        if digest(p) == row["rgb_sha256"]
                    ]
                    if len(matches) != 1:
                        parser.error(f"Missing or ambiguous original RGB for frame {f}")
                    paths[f] = matches[0]
            images = archive_images(args.query_directory, paths, output=dest)
        save(
            dest / "result.json",
            dict(
                scene=receipt["scene"],
                query=receipt["query"],
                **context,
                map_replay_binding=binding,
                parent_query_sha256=digest(args.query_directory / "result.json"),
                memory_sha256=digest(dest / "memory.json"),
                memory_images=images,
            ),
        )
        dest.rename(args.output)
