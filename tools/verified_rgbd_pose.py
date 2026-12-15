"""Estimate an observation-only C2W correction against a frozen colored map.

Depth samples for fitting, selection and diagnostic reporting are disjoint.
These are consistency diagnostics against an existing reconstruction, not
absolute trajectory errors. No class or ground truth information is used.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def sample_surface(depth_mm, intrinsics, stride=11):
    """Return camera points, normals, pixel coordinates and partition IDs."""
    d = np.asarray(depth_mm, dtype=float) * 0.001
    v, u = np.mgrid[3 : d.shape[0] - 3 : stride, 3 : d.shape[1] - 3 : stride]
    inv = np.linalg.inv(np.asarray(intrinsics)[:3, :3])

    def points(x, y):
        return np.stack((x, y, np.ones_like(x)), axis=-1) @ inv.T * d[y, x, None]

    p = points(u, v)
    dx = points(u + 2, v) - points(u - 2, v)
    dy = points(u, v + 2) - points(u, v - 2)
    norm = np.cross(dx, dy)
    mag = np.linalg.norm(norm, axis=-1)
    good = (mag > 1e-6) & (p[:, :, 2] > 0.25) & (p[:, :, 2] < 6.0)
    for x, y in [(u + 2, v), (u - 2, v), (u, v + 2), (u, v - 2)]:
        good &= np.abs(d[y, x] - p[:, :, 2]) < 0.04
    fold = (u // stride + 2 * (v // stride)) % 5
    return p[good], norm[good] / mag[good, None], u[good], v[good], fold[good]


def to_world(p, pose):
    return p @ pose[:3, :3].T + pose[:3, 3]


class VerifiedPose:
    """Robust point-to-plane registration. Reject unsupported small corrections."""

    def __init__(self, xyz, rgb):
        self.tree = cKDTree(xyz)
        self.colors = np.asarray(rgb)
        if self.colors.shape != self.tree.data.shape:
            raise ValueError("Mismatch between map points and colors")

    def residual(self, p, pose):
        dist = self.tree.query(to_world(p, pose), distance_upper_bound=0.06)[0]
        return np.minimum(dist, 0.06)

    def refine(self, depth_mm, rgb, intrinsics, c2w):
        """Return corrected C2W and a compact record, preserving inputs."""
        pose = np.asarray(c2w, dtype=float).copy()
        p, n, u, v, fold = sample_surface(depth_mm, intrinsics)
        fit = fold >= 2
        validate = fold == 1
        test = fold == 0
        record = {
            "accepted": False,
            "reason": "few_depth",
            "test_count": int(test.sum()),
        }

        def finish(reason):
            accepted = reason == "accepted"
            out = pose if accepted else np.copy(c2w)
            before = self.residual(p[test], c2w)
            after = self.residual(p[test], out) if accepted else before
            record.update(
                accepted=accepted,
                reason=reason,
                before_mm=float(1000 * before.sum()),
                after_mm=float(1000 * after.sum()),
                before_2cm=int((before < 0.02).sum()),
                after_2cm=int((after < 0.02).sum()),
                before_5cm=int((before < 0.05).sum()),
                after_5cm=int((after < 0.05).sum()),
            )
            return out, record

        if fit.sum() < 200 or validate.sum() < 65:
            return finish("few_depth")
        measured = rgb[v[fit], u[fit]].astype(float)
        for _ in range(4):
            point = to_world(p[fit], pose)
            dis, idx = self.tree.query(point, distance_upper_bound=0.065)
            keep = np.flatnonzero(np.isfinite(dis))
            ok = np.abs(measured[keep] - self.colors[idx[keep]]).mean(axis=1) < 65
            keep = keep[ok]
            if len(keep) < max(150, 0.35 * len(point)):
                return finish("few_matches")
            normals = n[fit][keep] @ pose[:3, :3].T
            b = ((self.tree.data[idx[keep]] - point[keep]) * normals).sum(axis=1)
            A = np.column_stack((np.cross(point[keep] - pose[:3, 3], normals), normals))
            weights = 1 / np.sqrt(1 + (b / 0.014) ** 2)
            weighted = A.T * weights
            change = np.linalg.solve(
                weighted @ A + np.diag([35] * 3 + [20] * 3), weighted @ b
            )
            pose[:3, :3] = Rotation.from_rotvec(change[:3]).as_matrix() @ pose[:3, :3]
            pose[:3, 3] += change[3:]
            deg = np.rad2deg(
                Rotation.from_matrix(pose[:3, :3] @ c2w[:3, :3].T).magnitude()
            )
            shift = np.linalg.norm(pose[:3, 3] - c2w[:3, 3])
            record.update(proposed_mm=float(shift * 1000), proposed_deg=float(deg))
            if shift > 0.035 or deg > 1.5:
                return finish("drift")
            if np.linalg.norm(change) < 0.0001:
                break
        before = self.residual(p[validate], c2w)
        after = self.residual(p[validate], pose)
        gain = float((before - after).mean() * 1000)
        record.update(validation_gain_mm=gain)
        if (
            np.sum(before < 0.05) < 50
            or gain < 0.15
            or np.mean(after < 0.02) < np.mean(before < 0.02) - 0.01
        ):
            return finish("weak_gain")
        return finish("accepted")


def fuse_registered_views(
    original,
    alternate,
    vertices,
    rgb,
    depth_mm,
    corrected_c2w,
    primary_end,
    local_start,
    *,
    intrinsics=None,
    gravity=None,
):
    """Fill only supported rays. Keep every positive owner from the first render.

    Render both hypotheses with the same independent local submap calibration
    and the same occlusion filter. A missing-depth foreground can be recovered
    only from this stable local submap, over a hole or an unowned background.
    New primary samples require valid measured depth and a color match.
    """
    if (
        original.shape != alternate.shape
        or depth_mm.shape != original.shape
        or rgb.shape != (*original.shape, 3)
    ):
        raise ValueError("Incompatible image sizes")
    if not 0 <= primary_end <= local_start <= len(vertices):
        raise ValueError("Invalid submap partition")
    if np.any(
        (original < -1)
        | (original >= len(vertices))
        | (alternate < -1)
        | (alternate >= len(vertices))
    ):
        raise ValueError("Out-of-range vertex index")
    result = original.copy()
    y, x = np.nonzero((original != alternate) & (alternate >= 0))
    if not len(x):
        return result
    old = original[y, x]
    new = alternate[y, x]
    src = vertices[new]
    dist = depth_mm[y, x].astype(float) * 0.001
    color = np.column_stack([src[k] for k in ("red", "green", "blue")])
    rgb_error = np.abs(rgb[y, x].astype(float) - color).mean(axis=1)
    q = np.column_stack([src[k] for k in "xyz"])
    z = (q - corrected_c2w[:3, 3]) @ corrected_c2w[:3, 2]
    take = (
        (old < 0)
        & (new < primary_end)
        & (dist > 0.2)
        & (np.abs(dist - z) <= 0.035)
        & (rgb_error <= 38.0)
    )
    if gravity is not None:
        if intrinsics is None:
            raise ValueError("Intrinsics required for gravity filter")
        # Unowned surfaces are often the room shell behind an object. Only
        # expand an unlabeled owner onto a measured horizontal support.
        check = np.flatnonzero(take & (src["instance_id"] <= 0))
        if len(check) and min(depth_mm.shape) < 7:
            take[check] = False
        elif len(check):
            u, v = x[check], y[check]
            g = np.asarray(gravity, dtype=float)
            if g.shape != (3,) or not np.isfinite(g).all() or np.linalg.norm(g) < 1e-8:
                raise ValueError("Invalid gravity vector")
            g = g / np.linalg.norm(g)
            good = (
                (u >= 3)
                & (v >= 3)
                & (u < depth_mm.shape[1] - 3)
                & (v < depth_mm.shape[0] - 3)
            )
            u, v = u.clip(3, depth_mm.shape[1] - 4), v.clip(3, depth_mm.shape[0] - 4)
            inv = np.linalg.inv(np.asarray(intrinsics)[:3, :3])

            def rays(px, py):
                z = depth_mm[py, px] * 0.001
                good[:] &= np.abs(z - dist[check]) < 0.045
                return np.column_stack((px, py, np.ones(len(py)))) @ inv.T * z[:, None]

            du = rays(u + 3, v) - rays(u - 3, v)
            dv = rays(u, v + 3) - rays(u, v - 3)
            norm = np.cross(du, dv) @ corrected_c2w[:3, :3].T
            take[check] = good & (np.abs(norm @ g) > 0.8 * np.linalg.norm(norm, axis=1))
    unowned = (old < 0) | (vertices["instance_id"][old] <= 0)
    take |= (
        unowned
        & (new >= local_start)
        & (src["instance_id"] > 0)
        & (dist == 0)
        & (rgb_error <= 45.0)
    )
    result[y[take], x[take]] = new[take]
    return result


def fuse_level_views(
    original,
    alternate,
    vertices,
    rgb,
    depth_mm,
    corrected_c2w,
    primary_end,
    local_start,
    *,
    intrinsics,
    camera_trajectory,
):
    """Fuse a registered pair while checking horizontal unowned surfaces.

    Pass an N x 4 x 4 array of camera-to-world transforms in the same frame
    as the primary submap. The median camera Y axis approximates gravity for
    mostly upright captures. For a pitched or freely rotating camera, supply
    an IMU-derived gravity vector to fuse_registered_views directly instead.
    The returned raster indexes the unchanged input vertices.
    """
    poses = np.asarray(camera_trajectory, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 3:
        raise ValueError("At least three 4x4 camera-to-world poses are required")
    down = np.median(poses[:, :3, 1], axis=0)
    if not np.isfinite(down).all() or np.linalg.norm(down) < 0.5:
        raise ValueError("No stable vertical axis in the camera trajectory")
    return fuse_registered_views(
        original,
        alternate,
        vertices,
        rgb,
        depth_mm,
        np.asarray(corrected_c2w),
        primary_end,
        local_start,
        intrinsics=intrinsics,
        gravity=down,
    )
