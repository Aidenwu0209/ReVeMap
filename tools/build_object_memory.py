"""Chronological RGB-D evidence for a free-text query. Does not use the completed map."""

import argparse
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


def unpack_detections(directory, record, sensor, depth, k, pose, gray):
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
    for i, tr in enumerate(tracks):
        last = tr["last"]
        for j, det in enumerate(dets):
            center, old = det["center"], tr["anchor"]
            if det["grid_box"] is None:
                continue
            box = np.array(det["grid_box"], float)
            mid = (box[:2] + box[2:]) / 2
            diag = max(8.0, np.linalg.norm(box[2:] - box[:2]))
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
                    cost[i, j] = 0.12 + 0.3 * (1 - inside) + 0.15 * (1 - cover.mean())
            if tr["epoch"] != epoch:
                continue
            if center is not None and old is not None:
                ray = project(old, pose, k)
                if ray is None:
                    continue
                delta = np.linalg.norm(center - old)
                gate = min(0.45, max(0.12, 0.45 * max(det["span"], tr["span"])))
                err = np.linalg.norm(ray[:2] - mid)
                if delta < gate and err < max(12.0, 0.7 * diag):
                    cost[i, j] = min(
                        cost[i, j],
                        0.65 * delta / gate + 0.35 * err / max(12.0, 0.7 * diag),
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
        if cost[i, j] < 1 and not np.any(alternatives < cost[i, j] + 0.08):
            matches[int(j)] = int(i)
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


def build(directory, sensor_path, scene, term, *, context=None, stop_frame=None):
    observations = read(directory / "observations.json")
    if observations["query"] != term:
        raise ValueError("Query and observations differ")
    samples = {}
    for record in observations["frames"]:
        f = record["frame_id"]
        if type(f) is not int or f < 0 or f in samples:
            raise ValueError("Invalid or duplicated observation frame")
        samples[f] = record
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
            gray = cv2.cvtColor(sensor.color(f), cv2.COLOR_RGB2GRAY)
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
            dets = (
                unpack_detections(directory, samples[f], sensor, depth, k, pose, gray)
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
                            verified=False,
                        )
                else:
                    i = len(tracks)
                    tr = {
                        "epoch": epoch,
                        "anchor": None,
                        "span": 0.0,
                        "first_pose": None,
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
                    tr["anchor"], tr["span"] = center, det["span"]
                last = {
                    "frame_id": f,
                    "timestamp_us": timestamp,
                    "bbox_xyxy": det["bbox_xyxy"],
                    "score": det["score"],
                    "depth_samples": det["depth_samples"],
                    "depth_coverage": det["coverage"],
                    "xyz_m": None if center is None else np.round(center, 4).tolist(),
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
                        last_seen=last,
                        location=location,
                    )
                )
            for i, tr in enumerate(tracks):
                if i in seen:
                    continue
                reason, evidence = absent_evidence(tr, epoch, pose, k, depth, sampled)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-directory", type=Path, required=True)
    parser.add_argument("--sensor", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--capture-root", type=Path, help="Optional original RGB image directory"
    )
    args = parser.parse_args()
    receipt = read(args.query_directory / "result.json")
    if (
        digest(args.query_directory / "observations.json")
        != receipt["observation_sha256"]
    ):
        parser.error("Observation index does not match its receipt")
    map_receipt = read(args.map / "result.json")
    if (
        digest(args.sensor) != map_receipt["inputs"]["sensor"]
        or digest(args.map / "map_labeled.ply") != receipt["observed_map_sha256"]
    ):
        parser.error("The recording and published map must match the query receipt")
    context = dict(
        sensor_sha256=map_receipt["inputs"]["sensor"],
        observed_map_sha256=receipt["observed_map_sha256"],
        observation_sha256=receipt["observation_sha256"],
    )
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
            context=context,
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
                parent_query_sha256=digest(args.query_directory / "result.json"),
                memory_sha256=digest(dest / "memory.json"),
                memory_images=images,
            ),
        )
        dest.rename(args.output)
