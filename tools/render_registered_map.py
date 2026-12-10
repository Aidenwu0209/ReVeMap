"""Project a labeled PLY through recorded cameras and optional registered submaps."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from observed_color_guard import coordinates
from plyfile import PlyData
from render_observed_camera import digest, read


def camera_pose(value):
    pose = np.asarray(value, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)
    ):
        raise ValueError("Expected a finite rigid camera-to-world pose in metres")
    return pose


def projection_ranges(cal, camera, total, use_registration):
    """Resolve an ordered PLY partition. The device alias is used by existing packets."""
    submaps = {
        "device": {
            "recorded": "primary",
            "corrected": "registered_primary",
            "on_missing": "skip",
        },
        **cal.get("submaps", {}),
    }
    ranges = []
    cursor = 0
    for lower, upper, branch in cal["ranges"]:
        if (
            type(lower) is not int
            or type(upper) is not int
            or lower != cursor
            or not lower <= upper <= total
        ):
            raise ValueError("Camera ranges must partition all PLY vertices in order")
        cursor = upper
        if lower == upper:
            continue
        pose_key = branch
        corrected = False
        if branch in submaps:
            rule = submaps[branch]
            pose_key = rule["recorded"]
            missing = rule.get("on_missing", "skip")
            if missing not in ("skip", "recorded"):
                raise ValueError(f"Unknown missing-pose policy for {branch!r}")
            available = camera.get(rule["corrected"]) is not None
            if not available and missing == "skip":
                continue
            if available and use_registration:
                pose_key = rule["corrected"]
                corrected = True
        if camera.get(pose_key) is None:
            raise ValueError(f"No camera pose for PLY range {branch!r}")
        ranges.append((lower, upper, camera_pose(camera[pose_key]), bool(corrected)))
    if cursor != total:
        raise ValueError("Camera ranges do not cover the entire PLY")
    return ranges


def raster(cloud, ranges, k, shape, depth):
    """Nearest metric vertex per ray, with the one-pixel cross used by the recorded maps."""
    h, w = shape
    owner = np.full(h * w, -1, dtype="<i4")
    nearest = np.full(h * w, np.inf, np.float32)
    for lower, upper, pose, _ in ranges:
        camera = (coordinates(cloud[lower:upper]) - pose[:3, 3]) @ pose[:3, :3]
        z = camera[:, 2]
        ix = np.flatnonzero(np.isfinite(camera).all(axis=1) & (z > 0.22) & (z < 5.5))
        xy = camera[ix, :2] @ k[:2, :2].T
        x, y = np.rint(xy / z[ix, None] + k[:2, 2]).T.astype(np.int64)
        keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        ix, pixels = ix[keep], y[keep] * w + x[keep]
        # Stable order preserves the source renderer's later-vertex tie rule within a range.
        order = np.argsort(-z[ix], kind="stable")[::-1]
        pixels, index = np.unique(pixels[order], return_index=True)
        ix = ix[order[index]]
        closer = z[ix] < nearest[pixels]
        owner[pixels[closer]] = lower + ix[closer]
        nearest[pixels[closer]] = z[ix[closer]]
    owner = owner.reshape(shape)
    nearest = nearest.reshape(shape)
    out, best = owner.copy(), nearest.copy()
    for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        src = (slice(max(0, -dy), h - max(0, dy)), slice(max(0, -dx), w - max(0, dx)))
        dst = (slice(max(0, dy), h - max(0, -dy)), slice(max(0, dx), w - max(0, -dx)))
        closer = nearest[src] < best[dst]
        best[dst][closer] = nearest[src][closer]
        out[dst][closer] = owner[src][closer]
    if depth is not None:
        valid = (depth > 0.18) & (depth < 10)
        out[valid & (np.abs(best - depth) > np.maximum(0.075, 0.02 * depth))] = -1
    return out


def frame_data(directory, frame, cal):
    path = directory / "frames" / f"{frame}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if "depth_mm" in data:
                depth = data["depth_mm"].astype("f4") * 0.001
                if depth.ndim != 2 or min(depth.shape) <= 0:
                    raise ValueError("Expected a nonempty 2D depth_mm raster")
                return depth.shape, depth
            if "rgb" in data:
                rgb = data["rgb"]
                if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
                    raise ValueError("Expected a nonempty H x W x 3 RGB frame")
                return rgb.shape[:2], None
    shape = cal["frames"][str(frame)].get("shape", cal.get("shape"))
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(v) is not int or v <= 0 for v in shape)
    ):
        raise ValueError(
            "Provide depth_mm, an RGB frame or a positive [height, width] shape"
        )
    return tuple(shape), None


def run(map_path, directory, frame, output, classes_path=None, recorded_only=False):
    cal = read(directory / "cameras.json")
    if digest(map_path) != cal["map_sha"]:
        raise ValueError("PLY SHA256 differs from the camera metadata")
    classes_path = classes_path or map_path.with_name("classes.json")
    classes_sha = digest(classes_path)
    manifest_path = map_path.with_name("portable.json")
    expected_classes = cal.get("classes_sha")
    if manifest_path.is_file():
        manifest = read(manifest_path)
        if (
            manifest["map_sha"] != cal["map_sha"]
            or classes_sha != manifest["classes_sha"]
        ):
            raise ValueError("PLY or vocabulary differs from its portable map receipt")
    if expected_classes is not None and classes_sha != expected_classes:
        raise ValueError("Vocabulary SHA256 differs from the camera metadata")
    classes = read(classes_path)
    if not isinstance(classes, dict) or any(
        not isinstance(v, str) for v in classes.values()
    ):
        raise ValueError(
            "Expected a JSON object mapping semantic IDs to original names"
        )
    cloud = PlyData.read(map_path)["vertex"].data
    k = np.asarray(cal["K"], dtype=float)
    if (
        k.shape not in ((3, 3), (4, 4))
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("Expected finite 3x3 or 4x4 pinhole camera intrinsics")
    cam = cal["frames"].get(str(frame))
    if cam is None:
        raise ValueError(f"No camera metadata for frame {frame}")
    ranges = projection_ranges(cal, cam, len(cloud), not recorded_only)
    shape, depth = frame_data(directory, frame, cal)
    grid = raster(cloud, ranges, k, shape, depth)
    raster_sha = hashlib.sha256(grid.tobytes()).hexdigest()
    registered = any(row[3] for row in ranges)
    reference = cam.get("reference_raster_sha")
    if not recorded_only and reference and raster_sha != reference:
        raise ValueError("Registered vertex raster differs from its stored reference")
    result = {}
    valid = grid >= 0
    for field in ("semantic_id", "instance_id"):
        values = cloud[field]
        if values.dtype.kind not in "iu":
            raise ValueError(f"PLY {field} must use an integral type")
        labels = np.full(shape, -1, dtype=np.promote_types(values.dtype, np.int32))
        labels[valid] = values[grid[valid]]
        result[field] = labels
    if any(str(i) not in classes for i in np.unique(cloud["semantic_id"]) if i >= 0):
        raise ValueError("The vocabulary omits a PLY semantic ID")
    if output.suffix.lower() != ".npz":
        raise ValueError("Output path must end in .npz")
    if output.resolve().is_relative_to((directory / "frames").resolve()):
        raise ValueError("Output must be separate from the source frames directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / "raster.npz"
        np.savez_compressed(
            temp,
            vertex_index=grid,
            **result,
            classes_json=json.dumps(classes, ensure_ascii=False),
            map_sha256=cal["map_sha"],
            classes_sha256=classes_sha,
            vertex_index_sha256=raster_sha,
            registered_pose_used=registered,
            vertices_skipped_without_pose=len(cloud)
            - sum(upper - lower for lower, upper, _, _ in ranges),
            depth_available=depth is not None,
        )
        temp.replace(output)
    return raster_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="Complete labeled PLY")
    parser.add_argument(
        "camera_directory", type=Path, help="Contains cameras.json and optional frames/"
    )
    parser.add_argument("frame", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--classes",
        type=Path,
        help="Source vocabulary (default: classes.json beside PLY)",
    )
    parser.add_argument(
        "--recorded-only",
        action="store_true",
        help="Project eligible ranges with their recorded poses",
    )
    args = parser.parse_args()
    print(
        run(
            args.map,
            args.camera_directory,
            args.frame,
            args.output,
            args.classes,
            args.recorded_only,
        )
    )


if __name__ == "__main__":
    main()
