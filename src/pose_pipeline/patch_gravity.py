"""Recover an up vector when distinct floor patches have different elevations."""
import numpy as np


def _planar_patches(points):
    """Fit one normal per 60 cm cell, with measurable extent in two directions."""
    if len(points) < 64:
        return []
    points = points[::max(1, len(points) // 100_000)]
    cells = np.floor(points / .6).astype(np.int32)
    order = np.lexsort(cells.T)
    splits = np.flatnonzero(np.any(np.diff(cells[order], axis=0), axis=1)) + 1
    patches = []
    for group in np.split(order, splits):
        if len(group) < 20:
            continue
        sample = points[group]
        center = sample.mean(axis=0)
        offsets = sample - center
        values, axes = np.linalg.eigh(offsets.T @ offsets / len(sample))
        if values[1] >= .065**2 and values[0] <= min(.025**2, .12 * values[1]):
            patches.append((center, axes[:, 0]))
    return patches


def consensus_up(xyz, semantic, classes, cameras, previous):
    """Require agreement between local floor patches, wall normals and camera poses."""
    def patches_for(label):
        indices = [int(i) for i, word in classes.items() if word.strip().lower() == label]
        return _planar_patches(xyz[np.isin(semantic, indices)])

    floor, walls = patches_for("floor"), patches_for("wall")
    if min(len(floor), len(walls)) < 12:
        return None, previous
    camera_axes = -cameras[:, :3, 1]
    view = np.median(camera_axes, axis=0)
    view /= max(np.linalg.norm(view), 1e-12)
    centers, normals = map(np.asarray, zip(*floor))
    normals *= np.where(normals @ view > 0, 1., -1.)[:, None]
    facing = np.flatnonzero(normals @ view > .8)
    if len(facing) < 12:
        return None, previous
    # Count nearby orientations in normal space without a square pairwise array.
    from scipy.spatial import cKDTree
    directions = normals[facing]
    neighbors = cKDTree(directions)
    radius = np.sqrt(2 * (1 - .966))
    counts = neighbors.query_ball_point(directions, radius, return_length=True)
    best = int(np.argmax(counts))
    if counts[best] < max(12, .65 * len(facing)):
        return None, previous
    selected = facing[neighbors.query_ball_point(directions[best], radius)]
    up = np.median(normals[selected], axis=0)
    up /= np.linalg.norm(up)
    wall_normals = np.asarray([normal for _, normal in walls])
    vertical = wall_normals[np.abs(wall_normals @ up) < .20]
    if len(vertical) < max(12, .5 * len(walls)):
        return None, previous
    # Repeated measurements of one wall cannot constrain both roll and pitch.
    strength = np.linalg.eigvalsh(vertical.T @ vertical / len(vertical))[1]
    camera_agreement = np.mean(camera_axes @ up > .8)
    camera_height = np.median(cameras[:, :3, 3] @ up)
    below = np.mean(centers[selected] @ up < camera_height - .15)
    if strength < .10 or camera_agreement < .8 or below < .8:
        return None, previous
    return up, {
        "source": "orthogonal_walls_and_local_floor_normals",
        "floor_patch_count": len(floor), "aligned_floor_patches": len(selected),
        "wall_patch_count": len(walls), "aligned_walls": len(vertical),
        "wall_secondary_eigenvalue": float(strength), "floor_below_camera_share": float(below),
        "camera_up_agreement": float(camera_agreement),
        "global_floor_inlier_share": previous.get("floor_inlier_share"),
    }

