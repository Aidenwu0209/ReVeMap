"""Review proposed map additions using observed depth, color and estimated camera poses."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from render_observed_camera import digest, read
from render_registered_map import camera_pose
from scipy.spatial import cKDTree


def packet_file(root, name, checksum):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path) != checksum:
        raise ValueError(f"Invalid evidence file or checksum: {name}")
    return path


def proposals(data):
    world = data["xyz"].astype("f8")
    native = data["registered_xyz"].astype("f8") if "registered_xyz" in data else world
    rgb = data["rgb"]
    kind = data["source_kind"]
    if (
        world.ndim != 2
        or world.shape[1] != 3
        or native.shape != world.shape
        or rgb.shape != world.shape
        or rgb.dtype != np.uint8
        or kind.shape != (len(world),)
        or kind.dtype.kind not in "iu"
        or not np.isfinite(world).all()
        or not np.isfinite(native).all()
    ):
        raise ValueError(
            "Expected finite metric XYZ positions, uint8 RGB and one integer source kind per point"
        )
    return world, native, rgb, kind


def rays(native, kind, pose, intrinsics, shape):
    optics = (native - pose[:3, 3]) @ pose[:3, :3]
    z = optics[:, 2]
    x = np.rint(
        intrinsics[0, 0] * optics[:, 0] / np.maximum(z, 0.1) + intrinsics[0, 2]
    ).astype(np.int64)
    y = np.rint(
        intrinsics[1, 1] * optics[:, 1] / np.maximum(z, 0.1) + intrinsics[1, 2]
    ).astype(np.int64)
    h, w = shape
    indices = np.flatnonzero(
        (kind == 0) & (z > 0.25) & (z < 5.4) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    )
    return optics, indices, np.column_stack((x[indices], y[indices]))


class PoseEvidence:
    """Per-point evidence from distinct construction frames."""

    def __init__(self, n):
        self.observed = np.zeros(n, "i4")
        self.secondary_near = np.zeros(n, "i4")
        self.secondary_far = np.zeros(n, "i4")
        self.secondary_count = np.zeros(n, "i4")
        self.error_sum = np.zeros(n, "f4")
        self.beyond_30cm = np.zeros(n, "i4")
        self.direction_sum = np.zeros((n, 3), "f8")
        self.rgbd_near = np.zeros(n, "i4")
        self.rgbd_far = np.zeros(n, "i4")
        self.short_path_near = np.zeros(n, "i4")
        self.min_center = np.full((n, 3), np.inf)
        self.max_center = np.full((n, 3), -np.inf)

    def observe(self, i, optics, native, primary, frame):
        self.observed[i] += 1
        self.min_center[i] = np.minimum(self.min_center[i], primary[:3, 3])
        self.max_center[i] = np.maximum(self.max_center[i], primary[:3, 3])
        if frame.get("secondary") is not None:
            pose = camera_pose(frame["secondary"])
            delta = optics @ pose[:3, :3].T + pose[:3, 3] - native
            error = np.linalg.norm(delta, axis=1)
            self.secondary_near[i] += error < 0.095
            self.secondary_far[i] += error > 0.19
            self.secondary_count[i] += 1
            self.error_sum[i] += error
            self.beyond_30cm[i] += error > 0.30
            self.direction_sum[i] += delta / np.maximum(0.01, error)[:, None]
        if frame.get("rgbd_pose") is not None:
            pose = camera_pose(frame["rgbd_pose"])
            hops = frame["rgbd_hops"]
            if type(hops) is not int or hops < 0:
                raise ValueError("Expected nonnegative integer RGB-D path length")
            error = np.linalg.norm(
                optics @ pose[:3, :3].T + pose[:3, 3] - native, axis=1
            )
            self.rgbd_near[i] += error < 0.10 + 0.001 * hops
            self.rgbd_far[i] += error > 0.17 + min(0.075, 0.002 * hops)
            if hops <= 5:
                self.short_path_near[i] += error < 0.115

    def keep(self, world, kind):
        # The broad conflict test qualifies points for the persistent displacement test.
        rgbd_conflict = (
            (self.rgbd_far >= 2)
            & (self.rgbd_far >= 2 * self.rgbd_near + 1)
            & (self.short_path_near == 0)
        )
        secondary_conflict = (
            (self.secondary_near == 0)
            & (self.rgbd_near == 0)
            & (
                (self.secondary_far >= 3)
                | ((self.rgbd_far >= 1) & (self.secondary_far >= 2))
            )
        )
        i = np.flatnonzero((kind == 0) & (rgbd_conflict | secondary_conflict))
        keep = np.ones(len(world), bool)
        if not len(i):
            return keep
        neighbours = cKDTree(world).query(world[i], k=min(19, len(world)), workers=1)[1]
        if neighbours.ndim == 1:
            neighbours = neighbours[:, None]
        conflict_fraction = self.secondary_far / np.maximum(self.observed, 1)
        neighbourhood = conflict_fraction[neighbours].mean(axis=1).astype("f4")
        count = np.maximum(1, self.secondary_count[i])
        mean_error = (self.error_sum[i] / count).astype("f4")
        far_fraction = (self.beyond_30cm[i] / count).astype("f4")
        direction = (np.linalg.norm(self.direction_sum[i], axis=1) / count).astype("f4")
        span = np.linalg.norm(self.max_center[i] - self.min_center[i], axis=1).astype(
            "f4"
        )
        reject = (
            (self.secondary_far[i] >= 3)
            & (mean_error >= 0.40)
            & (far_fraction >= 0.75)
            & (direction >= 0.90)
            & (span >= 0.15)
            & (self.rgbd_near[i] == 0)
            & (neighbourhood >= 0.60)
        )
        keep[i[reject]] = False
        return keep


def decide(directory):
    directory = Path(directory)
    meta = read(directory / "manifest.json")
    with np.load(
        packet_file(directory, "proposals.npz", meta["proposal_sha"]),
        allow_pickle=False,
    ) as data:
        world, native, colors, kind = proposals(data)
    k = np.asarray(meta["K"], dtype="f8")
    shape = meta["shape"]
    if (
        k.shape not in ((3, 3), (4, 4))
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or len(shape) != 2
        or any(type(n) is not int or n < 1 for n in shape)
    ):
        raise ValueError("Invalid pinhole camera raster or intrinsics")
    evidence = PoseEvidence(len(world))
    seen = set()
    for frame in meta["frames"]:
        number = frame["frame"]
        if type(number) is not int or number < 0 or number in seen:
            raise ValueError("Each construction frame may contribute just once")
        seen.add(number)
        pose = camera_pose(frame["primary"])
        optics, indices, pixels = rays(native, kind, pose, k, shape)
        with np.load(
            packet_file(directory, frame["observations"], frame["sha"]),
            allow_pickle=False,
        ) as data:
            if not np.array_equal(indices, data["vertex"]) or not np.array_equal(
                pixels, data["uv"]
            ):
                raise ValueError("Stored observations do not match these camera rays")
            depth_mm = data["depth_mm"]
            rgb = data["rgb"]
            if (
                depth_mm.shape != indices.shape
                or depth_mm.dtype.kind not in "iu"
                or rgb.shape != (len(indices), 3)
                or rgb.dtype != np.uint8
            ):
                raise ValueError("Expected one measured depth and RGB per ray")
            depth = depth_mm.astype("f4") * 0.001
            color_error = np.abs(rgb.astype("i4") - colors[indices].astype("i4")).mean(
                axis=1
            )
        z = optics[indices, 2]
        witnessed = (np.abs(depth - z) < 0.038 + 0.004 * z) & (color_error < 32)
        i = indices[witnessed]
        evidence.observe(i, optics[i], native[i], pose, frame)
    keep = evidence.keep(world, kind)
    expected = meta.get("expected_keep_sha256")
    actual = hashlib.sha256(keep.tobytes()).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError("Decisions differ from the reference mask of this replay")
    return keep, actual


def review(directory, output):
    directory, output = Path(directory), Path(output)
    meta = read(directory / "manifest.json")
    sources = [
        directory / "proposals.npz",
        *(directory / f["observations"] for f in meta["frames"]),
    ]
    if output.suffix.lower() != ".npz" or any(
        output.resolve() == p.resolve() for p in sources
    ):
        raise ValueError(
            "Choose a separate output NPZ that preserves the source observations"
        )
    keep, checksum = decide(directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, keep=keep)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return {"total": len(keep), "removed": int((~keep).sum()), "keep_sha256": checksum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.packet, args.output), indent=2))


if __name__ == "__main__":
    main()
