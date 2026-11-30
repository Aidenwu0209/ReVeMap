"""Render a measured RGB-D frame from a labeled map and its two acquisition poses.

python tools/render_observed_camera.py --map map_labeled.ply --classes classes.json \
  --sensor scene.sens --geometry-receipt tight/result.json --frame 96 \
  --primary primary/joint/trajectory.json --secondary secondary/map/trajectory.json \
  --output frame96 --mask-directory semantic --mask-classes native/classes.json

For a production package use --scene ROOM --sensor ROOM.sens --frame 96
--output frame96 and optionally --view-conditioned. All camera pixels use the sensor
depth grid. A view-conditioned semantic override describes the current camera
ray. It never creates a new 3D object or modifies the source map.
"""

import argparse
import hashlib
import json
import struct
from contextlib import closing
from pathlib import Path

import numpy as np

from observed_color_guard import Sensor, coordinates
from retain_witnessed_doors import estimated_poses

# Camera and evidence tolerances are expressed in metric / pixel units.
RADIUS_PX = 2
MAX_TRANSLATION_M = 0.75
MAX_ROTATION_DEG = 35.0
MIN_TRANSLATION_M = 0.025
MIN_ROTATION_DEG = 2.0
MAX_REFERENCES = 32
MIN_CONFIDENCE = 0.70
MAX_RGB_MAE = 40.0
PROTECTED = {"door", "curtain", "showercurtain"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def name(label):
    return "".join(str(label).lower().split())


class AlignedSensor(Sensor):
    """Register original RGB and resized-color SAM masks to depth camera rays."""

    def __init__(self, path):
        super().__init__(path)
        with Path(path).open("rb") as f:
            _, size = struct.unpack("<IQ", f.read(12))
            f.seek(size, 1)
            color_k = np.frombuffer(f.read(64), "<f4").reshape(4, 4)[:3, :3]
        h, w = self.shape
        ch, cw = self.color_shape
        self.aligned = self.shape == self.color_shape and np.allclose(
            color_k, self.k[:3, :3]
        )
        self.color_valid = np.ones(self.shape, bool)
        if self.aligned:
            return
        y, x = np.mgrid[:h, :w]
        rays = np.stack((x.ravel(), y.ravel(), np.ones(h * w)))
        q = (color_k @ np.linalg.inv(self.k[:3, :3])) @ rays
        self.mx = (q[0] / q[2]).reshape(h, w).astype("f4")
        self.my = (q[1] / q[2]).reshape(h, w).astype("f4")
        self.color_valid = (
            (self.mx >= 0) & (self.mx <= cw - 1) & (self.my >= 0) & (self.my <= ch - 1)
        )
        self.mask_x = (self.mx + 0.5) * (w / cw) - 0.5
        self.mask_y = (self.my + 0.5) * (h / ch) - 0.5

    def color(self, frame):
        if self.aligned:
            return super().color(frame)
        import cv2

        offset, size = self.color_offsets[frame]
        self.stream.seek(offset)
        data = np.frombuffer(self.stream.read(size), "u1")
        if self.color_format == 0:
            rgb = data.reshape(*self.color_shape, 3)
        elif self.color_format in (1, 2):
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != self.color_shape:
                raise ValueError("Invalid recorded color frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("Unsupported recorded color encoding")
        return cv2.remap(rgb, self.mx, self.my, cv2.INTER_LINEAR)

    def align_mask(self, sem, conf):
        if self.aligned:
            return sem, conf
        import cv2

        return (
            cv2.remap(sem.astype("i4"), self.mask_x, self.mask_y, cv2.INTER_NEAREST),
            cv2.remap(conf.astype("f4"), self.mask_x, self.mask_y, cv2.INTER_NEAREST),
        )


def project(points, pose, k, shape):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    # Keep edge splats that intersect the sensor.
    i = np.flatnonzero(np.isfinite(camera).all(axis=1) & (z > 0.18) & (z < 10.0))
    uv = (camera[i, :2] / z[i, None]) @ k[:2, :2].T + k[:2, 2]
    h, w = shape
    keep = (
        (uv[:, 0] >= -RADIUS_PX)
        & (uv[:, 0] < w + RADIUS_PX)
        & (uv[:, 1] >= -RADIUS_PX)
        & (uv[:, 1] < h + RADIUS_PX)
    )
    return i[keep], uv[keep], z[i[keep]]


def raster(points, branches, frame, k, depth_mm):
    """Choose the closest projected vertex agreeing with measured depth per pixel."""
    h, w = depth_mm.shape
    depth = depth_mm.ravel().astype("f4") * 0.001
    owner = np.full(h * w, -1, "i8")
    best_xy = np.full(h * w, np.inf)
    best_z = np.full(h * w, np.inf)
    for start, end, poses in branches:
        if frame not in poses or start == end:
            continue
        ix, uv, z = project(points[start:end], poses[frame], k, (h, w))
        center = np.rint(uv).astype("i4")
        for dy in range(-RADIUS_PX, RADIUS_PX + 1):
            for dx in range(-RADIUS_PX, RADIUS_PX + 1):
                x = center[:, 0] + dx
                y = center[:, 1] + dy
                dist2 = (x - uv[:, 0]) ** 2 + (y - uv[:, 1]) ** 2
                keep = np.flatnonzero(
                    (x >= 0) & (x < w) & (y >= 0) & (y < h) & (dist2 <= RADIUS_PX**2)
                )
                pix = y[keep] * w + x[keep]
                err = np.abs(z[keep] - depth[pix])
                valid = (
                    (depth[pix] > 0.18)
                    & (depth[pix] < 10.0)
                    & (err <= np.maximum(0.075, 0.02 * depth[pix]))
                )
                keep, pix, err = keep[valid], pix[valid], err[valid]
                if len(pix) == 0:
                    continue
                ids, dist = ix[keep] + start, dist2[keep]
                order = np.lexsort((ids, err, dist, pix))
                first = order[np.r_[True, np.diff(pix[order]) != 0]]
                p, i, d, e = pix[first], ids[first], dist[first], err[first]
                better = (
                    (d < best_xy[p])
                    | ((d == best_xy[p]) & (e < best_z[p]))
                    | ((d == best_xy[p]) & (e == best_z[p]) & (i < owner[p]))
                )
                p = p[better]
                owner[p], best_xy[p], best_z[p] = i[better], d[better], e[better]
    return owner.reshape(h, w), best_z.reshape(h, w).astype("f4")


def pose_distance(a, b):
    tr = np.trace(a[:3, :3].T @ b[:3, :3])
    angle = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(angle)


def references(frame, poses, available):
    if frame not in poses:
        return []
    nearby = []
    for fid in available:
        if fid == frame or fid not in poses:
            continue
        d, a = pose_distance(poses[frame], poses[fid])
        if d <= MAX_TRANSLATION_M and a <= MAX_ROTATION_DEG:
            nearby.append(
                (d / MAX_TRANSLATION_M + a / MAX_ROTATION_DEG, abs(fid - frame), fid)
            )
    selected = []
    for _, _, fid in sorted(nearby):
        if any(
            d < MIN_TRANSLATION_M and a < MIN_ROTATION_DEG
            for d, a in (pose_distance(poses[fid], poses[j]) for j in selected)
        ):
            continue
        selected.append(fid)
        if len(selected) == MAX_REFERENCES:
            break
    return selected


def interior(semantic, confidence):
    trusted = np.zeros(semantic.shape, bool)
    c = semantic[1:-1, 1:-1]
    trusted[1:-1, 1:-1] = (
        (c > 0)
        & (confidence[1:-1, 1:-1] >= MIN_CONFIDENCE)
        & (c == semantic[1:-1, :-2])
        & (c == semantic[1:-1, 2:])
        & (c == semantic[:-2, 1:-1])
        & (c == semantic[2:, 1:-1])
    )
    return trusted


def window_evidence(
    points, branches, frame, camera, rgb, owner, static, labels, mask_dir, mask_classes
):
    raw_window = {k for k, v in mask_classes.items() if name(v) == "window"}
    out_window = [k for k, v in labels.items() if name(v) == "window"]
    if not raw_window or len(out_window) != 1:
        raise ValueError("Expected an unambiguous window class in both dictionaries")
    protected = [k for k, v in labels.items() if name(v) in PROTECTED]
    rows = read(mask_dir / "FRAMES.json")
    ledger = {int(r["frame_id"]): r["mask_sha256"] for r in rows}
    if len(ledger) != len(rows) or any(
        f < 0 or f >= len(camera.offsets) for f in ledger
    ):
        raise ValueError("Invalid mask frame IDs")
    flat = owner.ravel()
    query_rgb = rgb.reshape(-1, 3).astype("i2")
    eligible = (
        (flat >= 0)
        & camera.color_valid.ravel()
        & ~np.isin(static.ravel(), protected + out_window)
    )
    yes = np.zeros(flat.shape, "u1")
    no = np.zeros_like(yes)
    branch_frames = []
    streams = {}
    for start, end, poses in branches:
        chosen = references(frame, poses, ledger)
        branch_frames.append(chosen)
        pixels = np.flatnonzero(eligible & (flat >= start) & (flat < end))
        if not pixels.size:
            continue
        vertices, inverse = np.unique(flat[pixels], return_inverse=True)
        for f in chosen:
            streams.setdefault(f, []).append(
                (points[vertices], poses[f], pixels, inverse)
            )
    for fid, jobs in sorted(streams.items()):
        path = mask_dir / "frames" / f"{fid:06d}.npz"
        if digest(path) != ledger[fid]:
            raise ValueError(f"Mask SHA256 mismatch for frame {fid}")
        with np.load(path, allow_pickle=False) as z:
            sem, conf = z["semantic"], z["confidence"]
        if sem.shape != camera.shape or conf.shape != sem.shape:
            raise ValueError("SAM masks must use the registered depth grid")
        sem, conf = camera.align_mask(sem, conf)
        trusted = interior(sem, conf) & camera.color_valid
        ref_rgb = camera.color(fid).astype("i2")
        depth = camera.depth(fid).astype("f4") * 0.001
        for xyz, pose, pixels, inverse in jobs:
            idx, uv, z = project(xyz, pose, camera.k, camera.shape)
            xy = np.rint(uv).astype("i4")
            x, y = xy.T
            h, w = camera.shape
            keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            idx, x, y, z = idx[keep], x[keep], y[keep], z[keep]
            measured = depth[y, x]
            ok = (
                (measured > 0.18)
                & trusted[y, x]
                & (np.abs(measured - z) <= 0.04 + 0.008 * z)
            )
            ref_pixel = np.full(len(xyz), -1, "i4")
            ref_pixel[idx[ok]] = y[ok] * w + x[ok]
            rp = ref_pixel[inverse]
            ok = rp >= 0
            p, rp = pixels[ok], rp[ok]
            color_ok = (
                np.abs(query_rgb[p] - ref_rgb.reshape(-1, 3)[rp]).mean(axis=1)
                <= MAX_RGB_MAE
            )
            p, rp = p[color_ok], rp[color_ok]
            window = np.isin(sem.ravel()[rp], list(raw_window))
            yes[p[window]] += 1
            no[p[~window]] += 1
    changes = eligible & (yes >= 2) & (yes > no)
    corrected = static.copy()
    corrected.ravel()[changes] = out_window[0]
    info = {
        "primary_references": branch_frames[0],
        "secondary_references": branch_frames[1],
        "mask_sha256_by_frame": {f: ledger[f] for f in sorted(streams)},
    }
    return corrected, yes.reshape(owner.shape), no.reshape(owner.shape), info


def colors(label):
    fixed = {
        "window": (80, 184, 226),
        "door": (177, 103, 53),
        "wall": (170, 165, 157),
        "floor": (118, 110, 91),
        "box": (245, 182, 73),
        "curtain": (177, 95, 187),
        "unknown": (95, 95, 95),
        "unlabeled": (110, 110, 110),
    }
    return fixed.get(
        name(label),
        tuple(60 + b % 165 for b in hashlib.sha256(label.encode()).digest()[:3]),
    )


def make_image(path, rgb, static, corrected, classes, enabled, pose_status):
    from PIL import Image, ImageDraw

    h, w = static.shape

    def paint(values):
        out = np.full((h, w, 3), (21, 26, 34), "u1")
        for code in np.unique(values[values >= 0]):
            out[values == code] = colors(classes[int(code)])
        return out

    title = "Static map" if pose_status == "both" else "Static map / " + pose_status
    panels = [("Sensor RGB", rgb), (title, paint(static))]
    if enabled:
        panels.append(("View-conditioned window", paint(corrected)))
    canvas_w = max(w * len(panels), 440)
    labels = sorted(set(np.unique(static)) | set(np.unique(corrected)))
    names = [classes[int(v)] for v in labels if v >= 0]
    rows = []
    x, y = 12, 0
    for label in ["No coverage"] + names:
        width = max(94, 6 * len(label) + 32)
        if x + width > canvas_w:
            x, y = 12, y + 21
        rows.append((label, x, y))
        x += width
    image = Image.new("RGB", (canvas_w, h + 64 + y), (247, 247, 245))
    d = ImageDraw.Draw(image)
    for j, (title, panel) in enumerate(panels):
        d.text((j * w + 10, 9), title, fill=(24, 27, 32))
        image.paste(Image.fromarray(panel), (j * w, 29))
    for label, x, y in rows:
        color = (21, 26, 34) if label == "No coverage" else colors(label)
        d.rectangle((x, h + 40 + y, x + 11, h + 50 + y), fill=color)
        d.text((x + 15, h + 39 + y), label, fill=(24, 27, 32))
    image.save(path)


def resolve_inputs(args):
    if args.scene:
        root = args.scene
        obs = root / "observations"
        defaults = {
            "map": root / "map_labeled.ply",
            "classes": root / "classes.json",
            "geometry_receipt": root / "result.json",
        }
        for key, path in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, path)
        for key in ("primary", "secondary"):
            path = obs / (key + "_trajectory.json")
            if getattr(args, key) is None and path.is_file():
                setattr(args, key, path)
        if args.sensor is None:
            args.sensor = next(
                (
                    s
                    for s in (obs / "sensor.sens", root / (root.name + ".sens"))
                    if s.exists()
                ),
                None,
            )
        if args.view_conditioned:
            args.mask_directory = args.mask_directory or obs / "semantic"
            args.mask_classes = args.mask_classes or next(
                (
                    p
                    for p in (root / "native_classes.json", obs / "native_classes.json")
                    if p.exists()
                ),
                None,
            )
    for k in ("map", "classes", "sensor", "geometry_receipt"):
        if getattr(args, k) is None:
            raise ValueError(
                f"Missing --{k.replace('_','-')} (or its production package file)"
            )
    if args.view_conditioned and not args.mask_directory:
        raise ValueError("View-conditioned rendering requires a SAM mask directory")
    return args


def run(args):
    from plyfile import PlyData

    args = resolve_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {
        "map": args.map,
        "classes": args.classes,
        "sensor": args.sensor,
        "geometry_receipt": args.geometry_receipt,
    }
    for key in ("primary", "secondary"):
        path = getattr(args, key)
        if path is not None:
            paths[key + "_trajectory"] = path
    enabled = args.mask_directory is not None
    if enabled != (args.mask_classes is not None):
        raise ValueError("Pass both mask directory and mask classes")
    if enabled:
        paths.update(
            mask_manifest=args.mask_directory / "FRAMES.json",
            mask_classes=args.mask_classes,
        )
    hashes = {k: digest(p) for k, p in paths.items()}
    receipt = read(args.geometry_receipt)
    for k in ("sensor", "primary_trajectory", "secondary_trajectory"):
        if k in paths and hashes[k] != receipt["inputs"].get(k):
            raise ValueError(f"Geometry provenance mismatch for {k}")
    cls = {int(k): str(v) for k, v in read(args.classes).items()}
    vertices = PlyData.read(str(args.map))["vertex"].data
    points = coordinates(vertices)
    cut = int(receipt["primary_vertices"])
    tail = len(points) - cut
    if not 0 <= cut <= len(points) or tail != receipt.get(
        "appended_measured_vertices", tail
    ):
        raise ValueError("PLY vertex partition does not agree with geometry receipt")
    sem, inst = vertices["semantic_id"], vertices["instance_id"]
    if set(map(int, np.unique(sem))) - set(cls):
        raise ValueError("Missing PLY semantic ID in class dictionary")
    branches = [
        (0, cut, estimated_poses(args.primary)[0] if args.primary else {}),
        (
            cut,
            len(points),
            estimated_poses(args.secondary)[0] if args.secondary else {},
        ),
    ]
    with closing(AlignedSensor(args.sensor)) as camera:
        if not 0 <= args.frame < len(camera.offsets):
            raise ValueError("Query frame is outside the sensor")
        depth = camera.depth(args.frame)
        rgb = camera.color(args.frame)
        owner, residual = raster(points, branches, args.frame, camera.k, depth)
        covered = owner >= 0
        static = np.full(owner.shape, -1, "i4")
        instance = np.full(owner.shape, -1, "i8")
        static[covered] = sem[owner[covered]]
        instance[covered] = inst[owner[covered]]
        if enabled:
            raw_cls = {int(k): str(v) for k, v in read(args.mask_classes).items()}
            corrected, yes, no, info = window_evidence(
                points,
                branches,
                args.frame,
                camera,
                rgb,
                owner,
                static,
                cls,
                args.mask_directory,
                raw_cls,
            )
        else:
            corrected, yes, no, info = (
                static,
                np.zeros_like(static, "u1"),
                np.zeros_like(static, "u1"),
                {},
            )
    changed = corrected != static
    outputs = {
        "pixels": args.output / "camera_labels.npz",
        "image": args.output / "camera_comparison.png",
    }
    np.savez_compressed(
        outputs["pixels"],
        static=static,
        view_conditioned=corrected,
        static_instance_id=instance,
        coverage=covered,
        vertex_index=owner,
        view_changed=changed,
        window_votes=yes,
        competing_votes=no,
        measured_depth_mm=depth,
        depth_residual_m=residual,
        rgb_coverage=camera.color_valid,
    )
    valid_branches = [
        key
        for key, (start, end, poses) in zip(("primary", "secondary"), branches)
        if start < end and args.frame in poses
    ]
    pose_status = {0: "no matched pose", 2: "both"}.get(len(valid_branches))
    if pose_status is None:
        pose_status = valid_branches[0] + " pose only"
    make_image(outputs["image"], rgb, static, corrected, cls, enabled, pose_status)
    result = {
        "frame": args.frame,
        "view_conditioned": enabled,
        "query_mask_used": False,
        "static_map_changed": False,
        "renderer_sha256": digest(__file__),
        "dependencies_sha256": {
            p: digest(Path(__file__).with_name(p))
            for p in ("observed_color_guard.py", "retain_witnessed_doors.py")
        },
        "primary_pose_valid": args.frame in branches[0][2],
        "secondary_pose_valid": args.frame in branches[1][2],
        "pose_status": pose_status,
        "rgb_registration": (
            "already_registered" if camera.aligned else "calibrated_to_depth"
        ),
        "vertices_without_primary_pose_source": cut if args.primary is None else 0,
        "vertices_without_secondary_pose_source": tail if args.secondary is None else 0,
        "depth_grid": list(depth.shape),
        "covered_pixels": int(covered.sum()),
        "no_coverage_code": -1,
        "changed_pixels": int(changed.sum()),
        "input_paths": {k: str(v.resolve()) for k, v in paths.items()},
        "input_sha256": hashes,
        "class_names": cls,
        "parameters": {
            "radius_px": RADIUS_PX,
            "static_depth_m": "max(0.075, 0.02 * measured_depth)",
            "reference_depth_m": "0.04 + 0.008 * projected_depth",
            "max_translation_m": MAX_TRANSLATION_M,
            "max_rotation_deg": MAX_ROTATION_DEG,
            "distinct_translation_m": MIN_TRANSLATION_M,
            "distinct_rotation_deg": MIN_ROTATION_DEG,
            "max_references_per_branch": MAX_REFERENCES,
            "max_measured_rgb_mae": MAX_RGB_MAE,
            "min_confidence": MIN_CONFIDENCE,
            "min_independent_votes": 2,
            "require_more_window_than_competing_votes": True,
            "protected_names": sorted(PROTECTED),
        },
        **info,
        "output_sha256": {k: digest(p) for k, p in outputs.items()},
    }
    (args.output / "receipt.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scene", type=Path, help="Production scene directory")
    for key in ("map", "classes", "sensor", "geometry-receipt", "primary", "secondary"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--view-conditioned",
        action="store_true",
        help="Enable SAM-based window evidence",
    )
    p.add_argument("--frame", required=True, type=int)
    p.add_argument("--mask-directory", type=Path)
    p.add_argument("--mask-classes", type=Path)
    return p


if __name__ == "__main__":
    data = run(parser().parse_args())
    print(
        json.dumps({k: data[k] for k in ("frame", "covered_pixels", "changed_pixels")})
    )
