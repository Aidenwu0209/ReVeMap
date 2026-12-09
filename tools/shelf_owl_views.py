"""Select raw depth-visible camera views for potential shelf-to-wall errors."""

from pathlib import Path

import numpy as np
from PIL import Image
from render_observed_camera import AlignedSensor
from shelf_contours import camera_shape


def depth_steps(pix, dep, k):
    h, w = dep.shape
    y, x = np.divmod(pix, w)
    z = dep.ravel()[pix].astype("f4")

    def getz(dy, dx):
        return dep[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)].astype("f4")

    lo, hi = getz(0, -2), getz(0, 2)
    a = z - lo
    b = hi - z
    gx = np.where(np.abs(a) < np.abs(b), a, b) / 2.0
    lo, hi = getz(-2, 0), getz(2, 0)
    a = z - lo
    b = hi - z
    gy = np.where(np.abs(a) < np.abs(b), a, b) / 2.0
    front = np.zeros(len(pix), bool)
    behind = np.zeros(len(pix), bool)
    continuous = np.zeros(len(pix), "i4")
    for dy, dx in (
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ):
        a = getz(dy * 6, dx * 6)
        b = getz(dy * 13, dx * 13)
        da = a - (z + 6 * dx * gx + 6 * dy * gy)
        db = b - (z + 13 * dx * gx + 13 * dy * gy)
        ok = (a > 0) & (b > 0)
        front |= ok & (da > 35) & (db > 42) & (da < 650) & (db < 900)
        behind |= ok & (da < -55) & (db < -75)
        continuous += ok & (np.abs(da) < 28) & (np.abs(db) < 40)
    return front & (continuous >= 2), behind & (continuous < 4)


def probe(cam, branches, pos, j, rgb, f, load_color):
    groups = []
    pp = []
    zz = []
    for lo, hi, poses in branches:
        if f not in poses:
            continue
        idx = np.flatnonzero((j >= lo) & (j < hi))
        if not len(idx):
            continue
        p = poses[f]
        v = (pos[j[idx]] - p[:3, 3]) @ p[:3, :3]
        z = v[:, 2]
        valid = (z > 0.20) & (z < 6)
        q = np.flatnonzero(valid)
        if not len(q):
            continue
        u = np.rint(v[q, 0] / z[q] * cam.k[0, 0] + cam.k[0, 2]).astype("i4")
        y = np.rint(v[q, 1] / z[q] * cam.k[1, 1] + cam.k[1, 2]).astype("i4")
        h, w = cam.color_valid.shape
        hit = (u >= 1) & (u < w - 1) & (y >= 1) & (y < h - 1)
        groups.extend(idx[q[hit]])
        pp.extend(y[hit] * w + u[hit])
        zz.extend(z[q[hit]])
    if not groups:
        return None
    ix = np.asarray(groups)
    px = np.asarray(pp)
    z = np.asarray(zz)
    dep = cam.depth(f)
    good = cam.color_valid.ravel()[px] & (
        np.abs(dep.ravel()[px] * 0.001 - z) <= 0.025 + 0.004 * z
    )
    ix, px = ix[good], px[good]
    if not len(ix):
        return None
    front = camera_shape(px, cam.k, dep)
    ix, px = ix[front], px[front]
    if not len(ix):
        return None
    photo = cam.color(f)
    yes = np.abs(photo.reshape(-1, 3)[px].astype("i2") - rgb[ix]).sum(1) <= 86
    ix, px = ix[yes], px[yes]
    if not len(ix):
        return None
    if not load_color:
        return ix
    fr, behind = depth_steps(px, dep, cam.k)
    return ix, px, dep, photo, fr, behind


def select_cameras(
    sensor,
    pos,
    branches,
    vertices,
    index,
    previous_frames,
    review_frames,
    native_frames,
    output,
):
    """Select different camera origins by depth- and RGB-verified coverage of current candidate points."""
    from run_shelf_boundary_review import digest

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not len(index):
        return []
    rgb = np.column_stack(
        [vertices[k][index] for k in ("red", "green", "blue")]
    ).astype("i2")
    poses = {}
    for _, _, ps in reversed(branches):
        poses.update(ps)
    reserved = {
        int(f) + d
        for f in set(previous_frames) | set(review_frames)
        for d in range(-3, 4)
    } | set(map(int, native_frames))
    candidates = sorted(set(poses) - reserved)
    if len(candidates) > 120:
        candidates = [
            candidates[i] for i in np.linspace(0, len(candidates) - 1, 120, dtype="i4")
        ]
    cam = AlignedSensor(sensor)
    seen = {}
    rows = []
    try:
        for f in candidates:
            visible = probe(cam, branches, pos, index, rgb, f, False)
            if visible is not None:
                seen[f] = visible
        count = np.zeros(len(index), "i2")
        used = []
        centers = []
        for _ in range(8):
            best = None
            for f, visible in seen.items():
                if f in used:
                    continue
                center = np.asarray(poses[f])[:3, 3]
                if any(np.linalg.norm(center - prior) < 0.20 for prior in centers):
                    continue
                gain = float(np.sum(1 / (1.0 + count[visible]) ** 1.4))
                if best is None or gain > best[0]:
                    best = (gain, f, center)
            if best is None:
                break
            _, f, center = best
            used.append(f)
            centers.append(center)
            count[seen[f]] += 1
        for f in used:
            vix, pixel, dep, photo, front, behind = probe(
                cam, branches, pos, index, rgb, f, True
            )
            image = output / f"{f:06d}.png"
            Image.fromarray(photo).save(image)
            evidence = output / f"{f:06d}.npz"
            np.savez_compressed(
                evidence,
                index=vix.astype("i4"),
                pixel=pixel.astype("i4"),
                depth=dep.ravel()[pixel],
                front=front,
                occluded=behind,
            )
            rows.append(
                {
                    "frame": f,
                    "center": np.asarray(poses[f])[:3, 3].tolist(),
                    "image": image.name,
                    "image_sha256": digest(image),
                    "projection": evidence.name,
                    "projection_sha256": digest(evidence),
                    "height": dep.shape[0],
                    "width": dep.shape[1],
                    "visible": len(vix),
                }
            )
    finally:
        cam.close()
    return rows
