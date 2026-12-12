"""Review fitted submap projections using live RGB-D and registered support masks."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fit_registered_surface import read_packet
from observed_color_guard import coordinates
from plyfile import PlyData
from render_registered_map import projection_ranges
from render_registered_map import run as render_map


def plane_evidence(dx, dy, samples, centre, predicted):
    """Near sparse boundaries, require two non-overlapping inverse-depth fits."""
    use = (
        (samples > 0.18)
        & (samples < 10)
        & (abs(samples - centre) < max(0.025, 0.006 * centre**2))
    )
    use &= (dx != 0) | (dy != 0)
    if use.sum() < 6:
        return False
    angles = np.sort(np.arctan2(dy[use], dx[use]))
    if np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() > np.pi + 1e-9:
        return False
    estimates = [centre]
    noise = []
    for parity in (0, 1):
        selected = use & ((dx + dy) % 2 == parity)
        if selected.sum() < 3:
            return False
        a = np.column_stack((dx[selected], dy[selected], np.ones(selected.sum())))
        coefficients, _, rank, _ = np.linalg.lstsq(a, 1 / samples[selected], rcond=None)
        inverse = a @ coefficients
        if rank < 3 or coefficients[-1] <= 0 or np.any(inverse <= 0):
            return False
        estimates.append(1 / coefficients[-1])
        noise.append(np.median(abs(1 / inverse - samples[selected])))
    agreement = max(0.012, 0.0025 * centre**2)
    return (
        np.ptp(estimates) <= agreement
        and max(noise) <= agreement
        and predicted > max(estimates) + max(0.03, 0.006 * centre**2, 3 * max(noise))
    )


def measured_foreground(depth, y, x, projected):
    """Return rays supported by a coherent dense patch or two independent plane fits."""
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
    padded = np.pad(depth.astype(float), 2, constant_values=np.nan)
    result = np.zeros(len(y), bool)
    for j, (row, col, z) in enumerate(zip(y, x, projected)):
        centre = float(depth[row, col])
        if not 0.18 < centre < 10 or z <= centre + 0.03:
            continue
        samples = padded[row + dy + 2, col + dx + 2]
        valid = samples[(samples > 0.18) & (samples < 10)]
        if len(valid) >= 18:
            median = np.median(valid)
            deviations = np.abs(valid - median)
            band = max(0.018, 0.004 * median**2)
            tolerance = max(0.03, 3 * 1.4826 * np.median(deviations), 0.006 * median**2)
            if (
                np.mean(deviations <= band) >= 0.8
                and abs(centre - median) <= band
                and z > max(centre, median) + tolerance
            ):
                result[j] = True
                continue
        result[j] = plane_evidence(dx, dy, samples, centre, z)
    return result


def owner_witness(rgb, depth, grid, cloud, first_new, y, x):
    """Use only visible original points near the measured foreground."""
    h, w = depth.shape
    dy, dx = np.mgrid[-4:5, -4:5]
    distance = np.hypot(dx, dy)
    yy, xx = y + dy, x + dx
    inner = (
        (distance > 0) & (distance <= 4) & (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    )
    yy, xx, dist = yy[inner], xx[inner], distance[inner]
    idx = grid[yy, xx]
    delta = abs(depth[y, x] - depth[yy, xx])
    colour = np.linalg.norm(rgb[y, x].astype(float) - rgb[yy, xx], axis=1)
    hit = (idx >= 0) & (idx < first_new) & (delta < 0.015) & (colour < 22)
    if hit.sum() < 3 or np.min(dist[hit]) > 2:
        return -1
    nearby = cloud[idx[hit]]
    labels = np.column_stack((nearby["instance_id"], nearby["semantic_id"]))
    pairs, inverse, counts = np.unique(
        labels, axis=0, return_inverse=True, return_counts=True
    )
    winner = counts.argmax()
    owner, word = pairs[winner]
    if owner <= 0 or word < 0 or owner == cloud["instance_id"][grid[y, x]]:
        return -1
    agreed = inverse.ravel() == winner
    if (
        counts[winner] < max(3, 0.85 * len(nearby))
        or np.unique(idx[hit][agreed]).size < 2
    ):
        return -1
    costs = dist[hit] / 4 + delta[hit] / 0.015 + colour[hit] / 22
    return idx[hit][np.argmin(np.where(agreed, costs, np.inf))]


def view_votes(world, view):
    pose = view["pose"]
    points = (world - pose[:3, 3]) @ pose[:3, :3]
    uvz = points @ view["K"][:3, :3].T
    uv = np.rint(uvz[:, :2] / np.maximum(0.1, uvz[:, 2:])).astype(int)
    w, h = view["support"].shape[::-1]
    inside = (
        (points[:, 2] > 0.22)
        & (points[:, 2] < 5.5)
        & (uv >= 0).all(1)
        & (uv < [w, h]).all(1)
    )
    x, y = np.clip(uv, [0, 0], [w - 1, h - 1]).T
    z = view["depth_m"][y, x]
    valid = (z > 0.18) & (z < 10)
    consistent = valid & (abs(points[:, 2] - z) <= np.maximum(0.075, 0.02 * z))
    support = inside & view["support"][y, x] & ~view["body"][y, x]
    part = inside & view["body"][y, x]
    return (
        support & (consistent | ~valid),
        part & (consistent | ~valid),
        support & consistent,
        part & consistent,
    )


def cross_view_support(world, views):
    """One depth-confirmed support and a second camera at least 10 cm away."""
    if len(views) < 2:
        return np.zeros(len(world), bool)
    support, part, measured, contrary = map(
        np.asarray, zip(*(view_votes(world, v) for v in views))
    )
    positions = np.asarray([v["pose"][:3, 3] for v in views])
    separated = np.zeros(len(world), bool)
    for j, confirmed in enumerate(measured):
        distant = np.linalg.norm(positions - positions[j], axis=1) >= 0.1
        separated |= confirmed & support[distant].any(0)
    return separated & ~contrary.any(0) & (support.sum(0) > part.sum(0))


def review(cloud, grid, rgb, depth, camera, intrinsics, first_new, views):
    y, x = np.where(grid >= first_new)
    if len(y) and camera is None:
        raise ValueError("The fitted part must use a registered camera")
    if len(y):
        z = (coordinates(cloud[grid[y, x]]) - camera[:3, 3]) @ camera[:3, 2]
        candidates = measured_foreground(depth, y, x, z)
        y, x = y[candidates], x[candidates]
        rays = (
            np.column_stack((x, y, np.ones(len(y))))
            @ np.linalg.inv(intrinsics[:3, :3]).T
        )
        world = (rays * depth[y, x, None]) @ camera[:3, :3].T + camera[:3, 3]
        accepted = cross_view_support(world, views)
        y, x = y[accepted], x[accepted]
    witnesses = np.array(
        [owner_witness(rgb, depth, grid, cloud, first_new, a, b) for a, b in zip(y, x)],
        dtype="i4",
    )
    keep = witnesses >= 0
    y, x, witnesses = y[keep], x[keep], witnesses[keep]
    # Keep the actual measured depth separate from the vertex that supplied the name.
    return {
        "pixel_y": y,
        "pixel_x": x,
        "live_depth_m": depth[y, x],
        "supporting_vertex": witnesses,
        "semantic_id": cloud["semantic_id"][witnesses],
        "instance_id": cloud["instance_id"][witnesses],
        "source_vertex": grid[y, x],
    }


def run(map_path, directory, sources, frame, first_new, output):
    if (
        output.suffix.lower() != ".npz"
        or output.resolve().is_relative_to((directory / "frames").resolve())
        or output.resolve().is_relative_to(sources.resolve())
    ):
        raise ValueError("Use an output .npz outside both input frame directories")
    spec = json.loads((sources / "sources.json").read_bytes())
    if any(
        v.get("source_frame") is None or int(v["source_frame"]) == frame
        for v in spec["views"]
    ):
        raise ValueError(
            "Every support view must have a source frame distinct from the reviewed frame"
        )
    _, views = read_packet(sources)
    cal = json.loads((directory / "cameras.json").read_bytes())
    cloud = PlyData.read(map_path)["vertex"].data
    last_start, last_stop, _ = cal["ranges"][-1]
    if not last_start <= first_new < last_stop or last_stop != len(cloud):
        raise ValueError(
            "The fitted surface must be a suffix of the final registered submap"
        )
    ranges = projection_ranges(cal, cal["frames"][str(frame)], len(cloud), True)
    pose = next(
        (p for lo, hi, p, registered in ranges if registered and lo <= first_new < hi),
        None,
    )
    with np.load(directory / "frames" / f"{frame}.npz", allow_pickle=False) as data:
        rgb = data["rgb"]
        depth = data["depth_mm"].astype("f4") * 0.001
    if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
        raise ValueError("Expected a uint8 RGB image aligned to the measured depth")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        raster_path = Path(work) / "projection.npz"
        raster_sha = render_map(map_path, directory, frame, raster_path)
        with np.load(raster_path, allow_pickle=False) as data:
            grid = data["vertex_index"]
            classes = data["classes_json"]
        result = review(
            cloud, grid, rgb, depth, pose, np.asarray(cal["K"]), first_new, views
        )
        temp = Path(work) / "live.npz"
        np.savez_compressed(
            temp,
            **result,
            classes_json=classes,
            frame=frame,
            map_sha256=cal["map_sha"],
            vertex_index_sha256=raster_sha,
        )
        temp.replace(output)
    return len(result["pixel_x"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("camera_directory", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("frame", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-new-vertex", type=int, required=True)
    args = parser.parse_args()
    count = run(
        args.map,
        args.camera_directory,
        args.sources,
        args.frame,
        args.first_new_vertex,
        args.output,
    )
    print(f"Updated {count} live foreground samples")


if __name__ == "__main__":
    main()
