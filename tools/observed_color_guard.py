"""Resolve curtain/door conflicts from already recorded SAM and VLM crop evidence.

The first native vertices in the tight map must still be in original order.
Return sparse PLY semantic/instance replacements. No geometry is re-estimated.
"""

import json
import re
import struct
import zlib
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def class_name(label):
    words = re.findall("[a-z]+", str(label).lower())
    if not words:
        return ""
    if (
        words[-1] in ("curtain", "curtains", "drape", "drapes", "drapery")
        and "shower" not in words
    ):
        return "curtain"
    if words[-1] in ("door", "doors") and not set(words) & {
        "cabinet",
        "wardrobe",
        "closet",
        "refrigerator",
        "shower",
        "cupboard",
    }:
        return "door"
    return "other"


class Sensor:
    """Read registered depth; skip recorded camera poses and color payloads."""

    def __init__(self, path):
        with ExitStack() as opened:
            self.stream = opened.enter_context(Path(path).open("rb"))
            self._index_frames(self.stream)
            self._resource = opened.pop_all()

    def close(self):
        self._resource.close()

    def _index_frames(self, f):
        version, length = struct.unpack("<IQ", f.read(12))
        if version != 4:
            raise ValueError("Expected a v4 sensor")
        f.seek(length, 1)
        calibration = np.frombuffer(f.read(256), "<f4").reshape(4, 4, 4)
        color_format, depth, cw, ch, w, h, scale, count = struct.unpack(
            "<iiIIIIfQ", f.read(36)
        )
        if (
            depth != 1
            or scale != 1000
            or not all(
                np.allclose(calibration[i], np.eye(4), atol=1e-5) for i in (1, 3)
            )
        ):
            raise ValueError("Unsupported depth encoding or extrinsics")
        self.k = calibration[2]
        self.shape = h, w
        self.scale = np.array([w / cw, h / ch, w / cw, h / ch])
        self.color_format = color_format
        self.color_shape = ch, cw
        self.color_offsets = []
        self.offsets = []
        self.color_timestamps_us = []
        for _ in range(count):
            f.seek(64, 1)
            color_time, _ = struct.unpack("<QQ", f.read(16))
            self.color_timestamps_us.append(color_time)
            nc, nd = struct.unpack("<QQ", f.read(16))
            self.color_offsets.append((f.tell(), nc))
            f.seek(nc, 1)
            self.offsets.append((f.tell(), nd))
            f.seek(nd, 1)

    def depth(self, frame):
        offset, size = self.offsets[frame]
        self.stream.seek(offset)
        return np.frombuffer(zlib.decompress(self.stream.read(size)), "<u2").reshape(
            self.shape
        )

    def color(self, frame):
        """Return recorded RGB on the registered depth grid."""
        import cv2

        offset, size = self.color_offsets[frame]
        self.stream.seek(offset)
        encoded = np.frombuffer(self.stream.read(size), dtype="u1")
        if self.color_format == 0:
            color = encoded.reshape(*self.color_shape, 3)
        elif self.color_format in (1, 2):
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is None or decoded.shape[:2] != self.color_shape:
                raise ValueError("Invalid recorded color frame")
            color = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("Unsupported recorded color encoding")
        if color.shape[:2] != self.shape:
            color = cv2.resize(color, self.shape[::-1], interpolation=cv2.INTER_AREA)
        return color


def crop_votes(points, records, expected, camera, poses, label_fn=class_name,
               min_votes=2, min_span=5):
    positive = np.zeros(len(points), dtype="i4")
    negative = np.zeros_like(positive)
    earliest = np.full(len(points), 2**30, dtype="i4")
    latest = np.full(len(points), -1, dtype="i4")
    for frame, crops in sorted(records.items()):
        pose = poses.get(frame)
        if pose is None:
            continue
        xyz = (points - pose[:3, 3]) @ pose[:3, :3]
        z = xyz[:, 2]
        u = np.rint(
            camera.k[0, 0] * xyz[:, 0] / np.maximum(0.1, z) + camera.k[0, 2]
        ).astype("i4")
        v = np.rint(
            camera.k[1, 1] * xyz[:, 1] / np.maximum(0.1, z) + camera.k[1, 2]
        ).astype("i4")
        h, w = camera.shape
        visible = np.flatnonzero(
            (z > 0.25) & (z < 5) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        )
        if not len(visible):
            continue
        measured = camera.depth(frame)[v[visible], u[visible]] * 0.001
        visible = visible[np.abs(measured - z[visible]) <= 0.045 + 0.006 * z[visible]]
        accepted = np.zeros(len(visible), bool)
        contested = np.zeros_like(accepted)
        for crop in crops:
            x0, y0, x1, y1 = np.array(crop["bbox_rgb"]) * camera.scale
            # Remove a margin from the 15 percent context padding of native RGB crops.
            dx, dy = (x1 - x0) * 0.10, (y1 - y0) * 0.10
            inside = (
                (u[visible] >= x0 + dx)
                & (u[visible] < x1 - dx)
                & (v[visible] >= y0 + dy)
                & (v[visible] < y1 - dy)
            )
            if label_fn(crop["label"]) == expected:
                accepted |= inside
            else:
                contested |= inside
        hit = visible[accepted & ~contested]
        positive[hit] += 1
        earliest[hit] = np.minimum(earliest[hit], frame)
        latest[hit] = frame
        negative[visible[contested]] += 1
    return (positive >= min_votes) & (latest - earliest >= min_span) & (positive >= 2 * negative + 1)


def coordinates(v):
    return np.column_stack([v[k] for k in ("x", "y", "z")])


def rgb(v):
    return np.column_stack([v[k] for k in ("red", "green", "blue")])


def grow_on_instance(native, obj, seeds, base, target, conflicts):
    """Grow only over color-compatible surface voxels of this same native instance."""
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    candidates = np.flatnonzero(
        obj & np.isin(base[: len(native)], [target, *conflicts])
    )
    seed_positions = np.searchsorted(candidates, seeds)
    positions = coordinates(native[candidates])
    colors = rgb(native[candidates]).astype("f4").reshape(-1, 1, 3) / 255.0
    lab = cv2.cvtColor(colors, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    grid, inv = np.unique(
        np.floor(positions / 0.06).astype("i4"), axis=0, return_inverse=True
    )
    inv = inv.reshape(-1)
    n = len(grid)
    counts = np.bincount(inv)
    center = np.column_stack(
        [np.bincount(inv, weights=positions[:, i]) / counts for i in range(3)]
    )
    mean_lab = np.column_stack(
        [np.bincount(inv, weights=lab[:, i]) / counts for i in range(3)]
    )
    # Distinct seed colors keep dark folds and directly lit fabric visible across the map.
    observed = np.unique(np.rint(lab[seed_positions] / 3).astype("i2"), axis=0) * 3.0
    valid = cKDTree(observed).query(mean_lab)[0] <= 28.0
    edges = cKDTree(center).query_pairs(0.12, output_type="ndarray")
    u, v = edges.T
    ok = (
        valid[u]
        & valid[v]
        & (np.linalg.norm(mean_lab[u] - mean_lab[v], axis=1) <= 18.0)
    )
    graph = coo_matrix((np.ones(ok.sum(), "u1"), (u[ok], v[ok])), shape=(n, n)).tocsr()
    _, component = connected_components(graph, directed=False)
    seed_voxels = np.unique(inv[seed_positions])
    touched = np.bincount(component[seed_voxels[valid[seed_voxels]]], minlength=n)
    in_supported_component = (touched[component[inv]] >= 3) & valid[inv]
    compatible = cKDTree(observed).query(lab)[0] <= 28.0
    expanded = candidates[
        in_supported_component & compatible & (base[candidates] != target)
    ]
    return np.union1d(seeds, expanded)


def surface_continuity(
    native, tight, native_classes, tight_classes, records, sensor, trajectory
):
    n = len(native)
    if len(tight) < n or any(
        not np.array_equal(native[k], tight[k][:n]) for k in ("red", "green", "blue")
    ):
        raise ValueError("Native and refined primary vertex order mismatch")
    native_id = {v: int(k) for k, v in native_classes.items()}
    refined_id = {v: int(k) for k, v in tight_classes.items()}
    native_sem, native_inst = native["semantic_id"], native["instance_id"]
    base, base_inst = tight["semantic_id"], tight["instance_id"]
    assignments = np.zeros(len(tight), "i4")
    target_sem = np.zeros(len(tight), "u1")
    next_id = int(base_inst.max()) + 1
    used_existing = set()
    audit = []
    camera = None
    try:
        for item in sorted(records, key=lambda row: row["instance_id"]):
            native_tag = item["instance_id"]
            cls = native_classes.get(str(item["semantic_id"]))
            if cls not in ("curtain", "door") or native_tag <= 0:
                continue
            eligible = defaultdict(list)
            supporting = set()
            for e in item["evidence"]:
                if (
                    not e.get("executed")
                    or not e.get("valid")
                    or e["candidate_instance_id"] != native_tag
                    or e["sam_class_id"] != native_id[cls]
                    or e["visible_points"] < 100
                    or e["projected_instance_share"] < 0.75
                ):
                    continue
                frame = int(e["frame_id"])
                eligible[frame].append(e)
                if class_name(e["label"]) == cls:
                    supporting.add(frame)
            if len(supporting) < 3 or max(supporting) - min(supporting) < 10:
                continue
            obj = (native_inst == native_tag) & (native_sem == native_id[cls])
            conflicts = (
                [refined_id["door"], refined_id["wall"]]
                if cls == "curtain"
                else [refined_id["curtain"]]
            )
            indices = np.flatnonzero(obj & np.isin(base[:n], conflicts))
            if len(indices) < 100:
                continue
            if camera is None:
                camera = Sensor(sensor)
                trajectory_data = json.loads(Path(trajectory).read_bytes())
                if (
                    trajectory_data.get("gt_at_inference")
                    or trajectory_data["matrix_convention"] != "T_world_camera_m"
                ):
                    raise ValueError("Expected estimated native poses")
                poses = {
                    p["frame_id"]: np.array(p["T_world_camera_m"]).reshape(4, 4)
                    for p in trajectory_data["poses"]
                    if p["valid"]
                }
            verified = crop_votes(
                coordinates(native[indices]), eligible, cls, camera, poses
            )
            changed = indices[verified]
            if len(changed) < 100:
                continue
            target = refined_id[cls]
            seed_count = len(changed)
            changed = grow_on_instance(native, obj, changed, base, target, conflicts)
            existing = base_inst[:n][obj & (base[:n] == target) & (base_inst[:n] > 0)]
            tags, counts = np.unique(existing, return_counts=True)
            tag = None
            if len(tags):
                best = counts.argmax()
                winner = int(tags[best])
                original_size = np.count_nonzero(
                    (base[:n] == target) & (base_inst[:n] == winner)
                )
                if (
                    counts[best] >= max(64, 0.7 * len(existing), 0.5 * original_size)
                    and winner not in used_existing
                ):
                    tag = winner
                    used_existing.add(winner)
            new = tag is None
            if new:
                tag = next_id
                next_id += 1
            assignments[changed] = tag
            target_sem[changed] = target
            audit.append(
                {
                    "native_instance": native_tag,
                    "category": cls,
                    "tight_instance": tag,
                    "new_instance": new,
                    "corroborating_frames": len(supporting),
                    "candidate_points": len(indices),
                    "directly_verified_primary": seed_count,
                    "verified_primary": len(changed),
                }
            )
    finally:
        if camera is not None:
            camera.close()

    # Only carry a verified ID onto an added point with three agreeing nearby primary samples.
    if audit and len(tight) > n:
        extra = (
            np.flatnonzero(
                np.isin(
                    base[n:],
                    [refined_id["curtain"], refined_id["door"], refined_id["wall"]],
                )
            )
            + n
        )
        if len(extra):
            d, neighbors = cKDTree(coordinates(tight[:n])).query(
                coordinates(tight[extra]), k=3, workers=1
            )
            tag = assignments[neighbors[:, 0]]
            new_class = target_sem[neighbors[:, 0]]
            nearby = (
                (d[:, -1] <= 0.08)
                & (tag > 0)
                & np.all(assignments[neighbors] == tag[:, None], axis=1)
            )
            same_source = np.all(base[neighbors] == base[extra, None], axis=1)
            same_color = (
                np.max(
                    np.abs(
                        rgb(tight[extra]).astype("i2")
                        - rgb(tight[neighbors[:, 0]]).astype("i2")
                    ),
                    axis=1,
                )
                <= 24
            )
            take = nearby & same_source & same_color & (base[extra] != new_class)
            assignments[extra[take]] = tag[take]
            target_sem[extra[take]] = new_class[take]
    idx = np.flatnonzero(assignments > 0).astype("i4")
    return idx, target_sem[idx], assignments[idx], audit


COLOR_TERMS = {
    "red": 0,
    "orange": 30,
    "yellow": 60,
    "green": 120,
    "teal": 168,
    "turquoise": 175,
    "cyan": 180,
    "blue": 228,
    "navy": 235,
    "purple": 275,
    "violet": 275,
    "pink": 330,
}


def rgb_features(colors):
    import cv2

    values = np.asarray(colors, dtype="f4").reshape(-1, 1, 3) / 255.0
    return (
        cv2.cvtColor(values, cv2.COLOR_RGB2HSV).reshape(-1, 3),
        cv2.cvtColor(values, cv2.COLOR_RGB2LAB).reshape(-1, 3),
    )


def hue_matches(hsv, color):
    angle = np.abs((hsv[:, 0] - COLOR_TERMS[color] + 180.0) % 360.0 - 180.0)
    return (angle <= 38) & (hsv[:, 1] >= 0.28) & (hsv[:, 2] >= 0.17)


def color_evidence(item, cls, class_code):
    by_color = defaultdict(set)
    frames = defaultdict(list)
    for e in item["evidence"]:
        if (
            not e.get("executed")
            or not e.get("valid")
            or e["candidate_instance_id"] != item["instance_id"]
            or e["sam_class_id"] != class_code
            or e["visible_points"] < 100
            or e["projected_instance_share"] < 0.75
        ):
            continue
        frame = int(e["frame_id"])
        name = class_name(e["label"])
        if name not in (cls, "door", "curtain"):
            continue
        frames[frame].append(e)
        if name == cls:
            for term in (
                set(re.findall("[a-z]+", e["label"].lower())) & COLOR_TERMS.keys()
            ):
                by_color[term].add(frame)
    if not by_color:
        return None
    term, supporting = max(sorted(by_color.items()), key=lambda pair: len(pair[1]))
    if len(supporting) < 3 or max(supporting) - min(supporting) < 10:
        return None
    return term, supporting, frames


def grow_colored_surface(vertices, indices, seeds, reference, color):
    """Find measured, connected surface voxels with a shared language and RGB color."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    hsv, lab = rgb_features(rgb(vertices[indices]))
    distance = cKDTree(reference).query(lab)[0]
    allowed = hue_matches(hsv, color) & (distance <= 19.0)
    subset = indices[allowed]
    if len(subset) == 0:
        return subset
    xyz = coordinates(vertices[subset])
    lab = lab[allowed]
    cells, inv = np.unique(
        np.floor(xyz / 0.06).astype("i4"), axis=0, return_inverse=True
    )
    inv = inv.reshape(-1)
    counts = np.bincount(inv)

    def means(x):
        return np.column_stack(
            [np.bincount(inv, weights=x[:, j]) / counts for j in range(x.shape[1])]
        )

    center = means(xyz)
    c = means(lab)
    u, v = cKDTree(center).query_pairs(0.14, output_type="ndarray").T
    close = np.linalg.norm(c[u] - c[v], axis=1) <= 15.0
    graph = coo_matrix(
        (np.ones(close.sum(), "u1"), (u[close], v[close])),
        shape=(len(cells), len(cells)),
    )
    _, components = connected_components(graph, directed=False)
    seed_voxels = np.unique(inv[np.isin(subset, seeds)])
    supported = np.bincount(components[seed_voxels], minlength=len(cells)) >= 3
    return subset[supported[components[inv]]]


def color_confirmed(
    native, tight, native_classes, tight_classes, records, sensor, trajectory
):
    n = len(native)
    if len(tight) < n or any(
        not np.array_equal(native[k], tight[k][:n]) for k in ("red", "green", "blue")
    ):
        raise ValueError(
            "Refined map must preserve the order of native primary vertices"
        )
    native_id = {v: int(k) for k, v in native_classes.items()}
    refined_id = {v: int(k) for k, v in tight_classes.items()}
    base = tight["semantic_id"]
    native_sem, native_inst = native["semantic_id"], native["instance_id"]
    assignments = np.zeros(len(tight), "i4")
    target_sem = np.zeros(len(tight), "u1")
    next_id = int(tight["instance_id"].max()) + 1
    used = set()
    groups = defaultdict(list)
    camera = None
    try:
        for rec in sorted(records, key=lambda x: x["instance_id"]):
            oid = rec["instance_id"]
            cls = native_classes.get(str(rec["semantic_id"]))
            if oid <= 0 or cls not in ("curtain", "door"):
                continue
            evidence = color_evidence(rec, cls, native_id[cls])
            if evidence is None:
                continue
            color, frames, boxes = evidence
            conflicts = (
                [refined_id["wall"], refined_id["door"]]
                if cls == "curtain"
                else [refined_id["curtain"]]
            )
            obj = np.flatnonzero(
                (native_inst == oid)
                & (native_sem == native_id[cls])
                & np.isin(base[:n], [refined_id[cls], *conflicts])
            )
            if len(obj) < 100:
                continue
            hsv, _ = rgb_features(rgb(native[obj]))
            colored = obj[hue_matches(hsv, color)]
            if len(colored) < 100:
                continue
            if camera is None:
                camera = Sensor(sensor)
                tr = json.loads(Path(trajectory).read_bytes())
                if tr["matrix_convention"] != "T_world_camera_m" or tr.get(
                    "gt_at_inference"
                ):
                    raise ValueError("Require native estimated poses")
                poses = {
                    p["frame_id"]: np.asarray(p["T_world_camera_m"]).reshape(4, 4)
                    for p in tr["poses"]
                    if p["valid"]
                }
            seed = colored[
                crop_votes(coordinates(native[colored]), boxes, cls, camera, poses)
            ]
            groups[cls, color].append((oid, colored, seed, len(frames), conflicts))
    finally:
        if camera is not None:
            camera.close()
    audits = []
    for (cls, color), items in groups.items():
        all_seed = np.unique(np.concatenate([x[2] for x in items]))
        if len(all_seed) < 100:
            continue
        _, seed_lab = rgb_features(rgb(native[all_seed]))
        reference = np.unique(np.rint(seed_lab / 3).astype("i2"), axis=0) * 3.0
        target = refined_id[cls]
        core_source = []
        core_ids = []
        for oid, domain, seed, count, conflicts in items:
            # A separate, repeatedly color-named native instance may share the measured
            # color model with the directly witnessed instance in this recording.
            _, lab = rgb_features(rgb(native[domain]))
            near = cKDTree(reference).query(lab)[0]
            anchors = np.union1d(seed, domain[near <= 8.0])
            grown = grow_colored_surface(native, domain, anchors, reference, color)
            if len(grown) < 100:
                continue
            changed = grown[np.isin(base[grown], conflicts)]
            existing = tight["instance_id"][grown[base[grown] == target]]
            tags, counts = np.unique(existing[existing > 0], return_counts=True)
            instance = None
            if len(tags):
                w = counts.argmax()
                tag = int(tags[w])
                entire = np.count_nonzero(
                    (base[:n] == target) & (tight["instance_id"][:n] == tag)
                )
                if (
                    counts[w] >= max(64, 0.7 * counts.sum(), 0.5 * entire)
                    and tag not in used
                ):
                    instance = tag
                    used.add(tag)
            if len(changed) < 100 and instance is None:
                continue
            new = instance is None
            if new:
                instance = next_id
                next_id += 1
            assignments[changed] = instance
            target_sem[changed] = target
            core_source.append(grown)
            core_ids.append(np.full(len(grown), instance, "i4"))
            audits.append(
                {
                    "native_instance": oid,
                    "category": cls,
                    "color": color,
                    "corroborating_color_frames": count,
                    "direct_points": len(seed),
                    "primary_core": len(changed),
                    "tight_instance": instance,
                    "new_instance": new,
                }
            )
        if cls != "curtain" or not core_source:
            continue
        cores = np.concatenate(core_source)
        tags = np.concatenate(core_ids)
        # Bridge missing native IDs only on neighboring, matched-color wall surfaces.
        # A native door or a refined door outside a witnessed native curtain stays protected.
        fringe = np.flatnonzero(
            (assignments[:n] == 0)
            & (base[:n] == refined_id["wall"])
            & np.isin(
                native_sem,
                [native_id["curtain"], native_id["unknown"], native_id["wall"]],
            )
        )
        domain = np.union1d(cores, fringe)
        grown = grow_colored_surface(native, domain, cores, reference, color)
        bridge = np.setdiff1d(grown, cores)
        if len(bridge):
            d, near = cKDTree(coordinates(tight[cores])).query(
                coordinates(tight[bridge]), k=3
            )
            take = (d[:, -1] <= 0.65) & np.all(
                tags[near] == tags[near[:, 0], None], axis=1
            )
            idx = bridge[take]
            assignments[idx] = tags[near[take, 0]]
            target_sem[idx] = target
            audits.append(
                {"category": cls, "color": color, "bridged_primary": len(idx)}
            )
    if audits and len(tight) > n:
        extra = (
            np.flatnonzero(
                np.isin(
                    base[n:],
                    [refined_id["curtain"], refined_id["door"], refined_id["wall"]],
                )
            )
            + n
        )
        if len(extra):
            d, near = cKDTree(coordinates(tight[:n])).query(
                coordinates(tight[extra]), k=3
            )
            tags = assignments[near]
            similar = (
                np.max(
                    np.abs(
                        rgb(tight[extra]).astype("i2")
                        - rgb(tight[near[:, 0]]).astype("i2")
                    ),
                    axis=1,
                )
                <= 24
            )
            take = (
                (d[:, -1] <= 0.08)
                & (tags[:, 0] > 0)
                & np.all(tags == tags[:, 0, None], axis=1)
                & similar
                & np.all(base[near] == base[extra, None], axis=1)
            )
            assignments[extra[take]] = tags[take, 0]
            target_sem[extra[take]] = target_sem[near[take, 0]]
    idx = np.flatnonzero(assignments > 0).astype("i4")
    return idx, target_sem[idx], assignments[idx], audits


def predict(native, tight, native_classes, tight_classes, records, sensor, trajectory):
    """Protect the contiguous, witnessed part of a color-confirmed physical object."""
    ix, sem, inst, color_audit = color_confirmed(
        native, tight, native_classes, tight_classes, records, sensor, trajectory
    )
    if not len(ix):
        return ix, sem, inst, color_audit
    certified = {
        int(row["native_instance"]): row
        for row in color_audit
        if row.get("direct_points", 0) >= 100
    }
    if not certified:
        return ix, sem, inst, color_audit
    records = [rec for rec in records if rec["instance_id"] in certified]
    jx, js, ji, continuity_audit = surface_continuity(
        native, tight, native_classes, tight_classes, records, sensor, trajectory
    )
    # Both arms originate from this same sealed primary point order. Use the verified
    # color arm's instance number for the witnessed object, including across additions.
    for rec in continuity_audit:
        match = certified[rec["native_instance"]]
        if rec["category"] != match["category"]:
            continue
        take = (ji == rec["tight_instance"]) & ~np.isin(jx, ix)
        restored = jx[take]
        if len(restored):
            ix = np.concatenate((ix, restored))
            sem = np.concatenate((sem, js[take]))
            inst = np.concatenate(
                (inst, np.full(len(restored), match["tight_instance"], dtype="i4"))
            )
        match["extra_from_witnessed_surface"] = len(restored)
    order = np.argsort(ix)
    return ix[order], sem[order], inst[order], color_audit
