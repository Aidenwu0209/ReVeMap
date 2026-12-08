"""Build a separate RGB-D observation layer for a free-text object already present in a map."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from observed_color_guard import coordinates
from plyfile import PlyData, PlyElement
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from split_observed_instances import matching_masks
from view_consensus import digest, norm


def project(x, pose, k, shape):
    c = (x - pose[:3, 3]) @ pose[:3, :3]
    z = c[:, 2]
    f = z.clip(0.1)
    h, w = shape
    u = np.rint(k[0, 0] * c[:, 0] / f + k[0, 2]).astype("i4")
    v = np.rint(k[1, 1] * c[:, 1] / f + k[1, 2]).astype("i4")
    j = np.flatnonzero((z > 0.2) & (z < 6) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    return j, v[j] * w + u[j], z[j]


def identity(seed_idx, xyz, ids, rgb, pose, cam, depth, photo, mask):
    if not len(seed_idx):
        return None
    j, px, z = project(xyz[seed_idx], pose, cam.k, cam.shape)
    j = seed_idx[j]
    dep = depth.ravel()[px] * 0.001
    dc = np.abs(rgb[j].astype("i2") - photo.reshape(-1, 3)[px].astype("i2")).mean(1)
    seen = (dep > 0.18) & (np.abs(dep - z) < 0.025 + 0.004 * z) & (dc <= 34)
    j, px = j[seen], px[seen]
    hit = mask.ravel()[px]
    if hit.sum() < 5:
        return None
    pairs = np.unique(np.stack((ids[j[hit]], px[hit]), axis=1), axis=0)
    who, n = np.unique(pairs[:, 0], return_counts=True)
    order = np.argsort(n)
    k = order[-1]
    oid = int(who[k])
    in_mask = int(n[k])
    visible = len(np.unique(px[ids[j] == oid]))
    if in_mask < max(5, 0.66 * n.sum(), 0.28 * visible):
        return None
    return oid


def voxel_reps(xyz, quality, size=0.01):
    ij = np.floor(xyz / size).astype("i4")
    q = np.lexsort((quality, ij[:, 2], ij[:, 1], ij[:, 0]))
    g = ij[q]
    return q[np.r_[True, np.any(g[1:] != g[:-1], axis=1)]] if len(q) else q


def collect_measurements(
    v, xyz, branches, cl, query, anchor_terms, sensor_path, open_rows, excluded
):
    """Use registered coordinates for ray checks. Each emitted point keeps its real source and witness frames."""
    query = query.strip().casefold()
    aliases = {norm(w) for w in [query, *anchor_terms]}
    br = branches
    opens = open_rows
    ids = v["instance_id"]
    labels = v["semantic_id"]
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")])
    alias = [int(k) for k, t in cl.items() if norm(t) in aliases]
    search = np.flatnonzero(np.isin(labels, alias) & (ids > 0))
    sets = [search[(search >= lo) & (search < hi)] for lo, hi, _ in br]
    groups = defaultdict(list)
    source_counts = Counter()
    cam = AlignedSensor(sensor_path)
    try:
        for f, op in sorted(opens.items()):
            if f in excluded:
                continue
            masks = []
            for path, rec in op:
                if query not in [t.strip().lower() for t in rec["queried_terms"]]:
                    continue
                for terms, _, m in matching_masks(path, rec, cam):
                    if query in [t.lower().strip() for t in terms]:
                        inside = cv2.erode(
                            m.astype("u1"), np.ones((5, 5), "u1")
                        ).astype(bool)
                        if inside.sum() >= 24:
                            masks.append((inside, m))
            if not masks:
                continue
            depth = cam.depth(f)
            photo = cam.color(f)
            source_counts["paired_frames"] += 1
            for bi, (_, _, poses) in enumerate(br):
                if f not in poses:
                    continue
                for inside, m in masks:
                    oid = identity(
                        sets[bi], xyz, ids, rgb, poses[f], cam, depth, photo, inside
                    )
                    if oid:
                        key = (bi, oid)
                        groups[key].append(
                            {
                                "frame": f,
                                "pose": poses[f],
                                "inner": inside,
                                "outer": cv2.dilate(
                                    m.astype("u1"), np.ones((9, 9), "u1")
                                ).astype(bool),
                                "depth": depth,
                                "rgb": photo,
                            }
                        )

        def extract(key, records):
            bi, oid = key
            lo, hi, _ = br[bi]
            uniq = sorted({rec["frame"] for rec in records})
            if len(uniq) < 2:
                return None
            # Multiple matching prompts or masks in the same frame count once.
            frames = {}
            for rec in records:
                f = rec["frame"]
                if f not in frames:
                    frames[f] = rec
                else:
                    frames[f]["inner"] = frames[f]["inner"] & rec["inner"]
                    frames[f]["outer"] = frames[f]["outer"] | rec["outer"]
            recs = list(frames.values())
            seed = np.flatnonzero(ids[lo:hi] == oid) + lo
            tree = cKDTree(xyz[seed])
            l = xyz[seed].min(0) - 0.23
            h = xyz[seed].max(0) + 0.23
            subset = (
                np.flatnonzero(np.all((xyz[lo:hi] >= l) & (xyz[lo:hi] <= h), axis=1))
                + lo
            )
            competing = subset[(ids[subset] > 0) & (ids[subset] != oid)]
            rival = cKDTree(xyz[competing]) if len(competing) else None
            xx = []
            rr = []
            source = []
            conf = []
            for rec in recs:
                f = rec["frame"]
                dep = rec["depth"] * 0.001
                mask = rec["inner"]
                _hh, _ww = mask.shape
                # Use only native, finite, non-edge depth samples. Keep the observed 3D coordinate.
                med = cv2.medianBlur(rec["depth"], 3).astype("f4") * 0.001
                yy, ux = np.nonzero(
                    mask & (dep > 0.2) & (dep < 6) & (np.abs(dep - med) <= 0.023)
                )
                keep = (yy % 2 == f % 2) & (ux % 2 == (f // 2) % 2)
                yy, ux = yy[keep], ux[keep]
                if not len(ux):
                    continue
                z = dep[yy, ux]
                pts = (
                    np.column_stack(
                        (
                            (ux - cam.k[0, 2]) * z / cam.k[0, 0],
                            (yy - cam.k[1, 2]) * z / cam.k[1, 1],
                            z,
                        )
                    )
                    @ rec["pose"][:3, :3].T
                    + rec["pose"][:3, 3]
                )
                col = rec["rgb"][yy, ux]
                dist, neighbors = tree.query(
                    pts, k=np.arange(1, min(24, len(seed)) + 1)
                )
                cd = np.abs(
                    rgb[seed[neighbors]].astype("i2") - col[:, None].astype("i2")
                ).mean(2)
                good = (
                    (dist[:, 0] > 0.006)
                    & (dist[:, 0] < 0.23)
                    & np.any((dist < 0.24) & (cd < 43), axis=1)
                )
                if rival:
                    rd, ri = rival.query(
                        pts, k=np.arange(1, min(8, len(competing)) + 1)
                    )
                    rc = np.abs(
                        rgb[competing[ri]].astype("i2") - col[:, None].astype("i2")
                    ).mean(2)
                    good &= ~np.any((rd < 0.018) & (rc < 28), axis=1)
                xx.append(pts[good])
                rr.append(col[good])
                source.append(np.full(good.sum(), f, "i4"))
                conf.append(dist[good, 0])
            if not xx:
                return None
            x = np.concatenate(xx).astype("f4")
            color = np.concatenate(rr)
            src = np.concatenate(source)
            distance = np.concatenate(conf)
            if not len(x):
                return None
            # Select candidate samples before looking into another frame. All accepted points are recorded rays.
            center = {a["frame"]: a["pose"][:3, 3] for a in recs}
            kept = []
            others = []
            quality = []
            support = []
            for f in np.unique(src):
                ix = np.flatnonzero(src == f)
                ix = ix[voxel_reps(x[ix], distance[ix], 0.008)]
                count = np.zeros(len(ix), "u2")
                second = np.full(len(ix), -1, "i4")
                bad = np.zeros(len(ix), bool)
                residual = np.full(len(ix), 1.0, "f4")
                for rec in recs:
                    g = rec["frame"]
                    if (
                        abs(g - int(f)) < 8
                        or np.linalg.norm(center[g] - center[int(f)]) < 0.055
                    ):
                        continue
                    j, px, z = project(x[ix], rec["pose"], cam.k, cam.shape)
                    z2 = rec["depth"].ravel()[px] * 0.001
                    dc = np.abs(
                        rec["rgb"].reshape(-1, 3)[px].astype("i2")
                        - color[ix[j]].astype("i2")
                    ).mean(1)
                    err = np.abs(z2 - z)
                    meas = (z2 > 0.2) & (err < 0.014 + 0.003 * z)
                    ok = meas & rec["inner"].ravel()[px] & (dc < 30)
                    pos = j[ok]
                    count[pos] += 1
                    selected = err[ok] < residual[pos]
                    second[pos[selected]] = g
                    residual[pos[selected]] = err[ok][selected]
                    bad[j[meas & (~rec["outer"].ravel()[px]) & (dc < 26)]] = True
                ok = (count >= 1) & ~bad
                kept.append(ix[ok])
                others.append(second[ok])
                quality.append(residual[ok])
                support.append(count[ok] + 1)
            kept = np.concatenate(kept)
            others = np.concatenate(others)
            quality = np.concatenate(quality)
            support = np.concatenate(support)
            if not len(kept):
                return None
            pos = voxel_reps(x[kept], quality - 0.001 * support, 0.010)
            ix = kept[pos]
            return (
                x[ix],
                color[ix],
                src[ix],
                others[pos],
                support[pos],
                quality[pos],
                bi,
                oid,
            )

        outputs = [
            r for pair, obs in groups.items() if (r := extract(pair, obs)) is not None
        ]
    finally:
        cam.close()
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("instance_id", "i4"),
        ("branch", "i1"),
        ("source_frame", "i4"),
        ("witness_frame", "i4"),
        ("views", "u2"),
        ("witness_depth_error", "f4"),
    ]
    data = []
    for x, c, src, wit, sup, res, bi, oid in outputs:
        z = np.empty(len(x), dtype=dtype)
        for k, col in zip(("x", "y", "z"), x.T):
            z[k] = col
        for k, col in zip(("red", "green", "blue"), c.T):
            z[k] = col
        z["instance_id"] = oid
        z["branch"] = bi
        z["source_frame"] = src
        z["witness_frame"] = wit
        z["views"] = sup
        z["witness_depth_error"] = res
        data.append(z)
    patch = np.concatenate(data) if data else np.empty(0, dtype=dtype)
    return patch, source_counts["paired_frames"]


def plane(points, weights):
    total = weights.sum(1)
    center = (points * weights[:, :, None]).sum(1) / np.maximum(total, 1e-10)[:, None]
    dx = points - center[:, None]
    cov = (
        np.einsum("nki,nkj,nk->nij", dx, dx, weights, optimize=True)
        / np.maximum(total, 1e-10)[:, None, None]
    )
    val, vec = np.linalg.eigh(cov)
    valid = (
        ((weights > 0).sum(1) >= 5)
        & (val[:, 1] > 0.000003)
        & (val[:, 0] < 0.28 * val[:, 1])
    )
    return center, vec[:, :, 0], valid


def label_measured_parts(patch, vertices, xyz, branches, classes, query, part_terms):
    """Surface terms describe the visible part. The object name and persistent identity remain separate."""
    v = patch
    old = vertices
    vocab = dict(classes)
    names = {w.strip().casefold(): int(i) for i, w in vocab.items()}
    whole = names.get(query.strip().casefold())
    if whole is None:
        whole = max(map(int, vocab)) + 1
        if len(v):
            vocab[str(whole)] = query
    fields = list(v.dtype.descr) + [
        ("surface_semantic_id", "<i4"),
        ("object_name_id", "<i4"),
        ("source_label", "<i4"),
        ("auto_apply", "u1"),
        ("semantic_id", "<i4"),
    ]
    x = np.empty(len(v), dtype=fields)
    for k in v.dtype.names:
        x[k] = v[k]
    x["surface_semantic_id"] = whole
    x["object_name_id"] = whole
    x["source_label"] = -1
    x["auto_apply"] = 0
    x["semantic_id"] = whole
    known = xyz
    new = coordinates(v)
    part_names = {w.strip().casefold() for w in part_terms}
    for side, (lo, hi, _) in enumerate(branches):
        for owner in np.unique(v["instance_id"][v["branch"] == side]):
            ix = np.flatnonzero((v["branch"] == side) & (v["instance_id"] == owner))
            pts = new[ix]
            if len(pts) < 5:
                continue
            depth_tree = cKDTree(pts)
            nd, ni = depth_tree.query(pts, k=np.arange(1, min(28, len(pts)) + 1))
            weights = np.exp(-np.square(nd / 0.036)) * (nd < 0.07)
            _, nn, nok = plane(pts[ni], weights)
            best = np.full(len(pts), np.inf)
            for code, word in vocab.items():
                if word.strip().lower() not in part_names:
                    continue
                part = int(code)
                anchors = (
                    np.flatnonzero(
                        (old["instance_id"][lo:hi] == owner)
                        & (old["semantic_id"][lo:hi] == part)
                    )
                    + lo
                )
                if len(anchors) < 8:
                    continue
                dist, nei = cKDTree(known[anchors]).query(
                    pts, k=np.arange(1, min(40, len(anchors)) + 1)
                )
                ww = np.exp(-np.square(dist / 0.085)) * (dist <= 0.15)
                center, normal, ok = plane(known[anchors[nei]], ww)
                residual = np.abs(np.sum((pts - center) * normal, 1))
                angle = np.abs(np.sum(nn * normal, axis=1))
                keep = (
                    ok
                    & (dist[:, 0] < 0.112)
                    & (residual < 0.026)
                    & (
                        (nok & (angle > 0.79))
                        | ((dist[:, 0] < 0.027) & (residual < 0.011))
                    )
                )
                merit = residual + 0.09 * dist[:, 0]
                use = keep & (merit < best)
                best[use] = merit[use]
                x["surface_semantic_id"][ix[use]] = part
                x["source_label"][ix[use]] = part

    objects = []
    for oid in np.unique(x["instance_id"]):
        m = x["instance_id"] == oid
        hist = Counter(
            classes[str(k)].strip().casefold()
            for k in old["semantic_id"][old["instance_id"] == oid]
        )
        supported = hist.get(query.strip().casefold(), 0) >= max(
            12, 0.5 * sum(hist.values())
        )
        x["auto_apply"][m] = supported
        objects.append(
            {
                "instance_id": int(oid),
                "object_name": query,
                "original_names": dict(hist),
                "eligible": bool(supported),
                "measured": int(m.sum()),
                "surfaces": dict(
                    Counter(vocab[str(k)] for k in x["surface_semantic_id"][m])
                ),
            }
        )
    return x, vocab, objects


def confirm_measured_parts(patch, vertices, branches, classes, part_names):
    """Confirm an observed part on an existing owner only when its two views see the same face."""
    if not len(patch):
        return
    names = {name.strip().casefold() for name in part_names}
    part_codes = {
        int(code) for code, name in classes.items() if name.strip().casefold() in names
    }
    eligible = (
        (patch["auto_apply"] == 0)
        & (patch["views"] >= 2)
        & (np.abs(patch["source_frame"] - patch["witness_frame"]) >= 8)
        & (patch["witness_depth_error"] <= 0.015)
    )
    measured = coordinates(patch)
    for side, (lo, hi, poses) in enumerate(branches):
        branch = patch["branch"] == side
        for owner in np.unique(patch["instance_id"][branch & eligible]):
            group = np.flatnonzero(branch & (patch["instance_id"] == owner))
            old_words = vertices["semantic_id"][lo:hi][
                vertices["instance_id"][lo:hi] == owner
            ]
            if len(old_words) < 16:
                continue
            codes, counts = np.unique(old_words, return_counts=True)
            top = counts.argmax()
            term = codes[top]
            if term not in part_codes or counts[top] < max(16, 0.60 * len(old_words)):
                continue
            candidates = (
                eligible[group]
                & (patch["source_label"][group] == term)
                & (patch["surface_semantic_id"][group] == term)
            )
            if not candidates.any():
                continue
            directions = []
            for field in ("source_frame", "witness_frame"):
                cameras = np.stack([poses[int(f)][:3, 3] for f in patch[field][group]])
                rays = cameras - measured[group]
                directions.append(
                    rays / np.maximum(1e-9, np.linalg.norm(rays, axis=1)[:, None])
                )
            # Include observations of the rear face even if they do not carry the proposed part word.
            all_rays = np.vstack(directions)
            axis = np.median(all_rays, axis=0)
            axis /= max(1e-9, np.linalg.norm(axis))
            agreement = all_rays @ axis
            if (agreement >= 0.55).mean() < 0.90 or (agreement < 0).mean() > 0.01:
                continue
            source, witness = directions
            accepted = group[
                candidates
                & (source @ axis >= 0.55)
                & (witness @ axis >= 0.55)
                & (np.sum(source * witness, axis=1) > 0.55)
            ]
            patch["auto_apply"][accepted] = 1
            patch["semantic_id"][accepted] = term


def align_to_map(measurements, xyz, registered, branches):
    """Carry real camera-frame measurements into the final map frame using corresponding original vertices."""
    for side, (lo, hi, _) in enumerate(branches):
        ix = np.flatnonzero(measurements["branch"] == side)
        if not len(ix) or hi == lo:
            continue
        ref = np.linspace(lo, hi - 1, min(4096, hi - lo), dtype=int)
        a, b = registered[ref].astype("f8"), xyz[ref].astype("f8")
        if np.array_equal(a, b):
            continue
        ca = a.mean(0)
        cb = b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rot = u @ vt
        if np.quantile(np.linalg.norm((a - ca) @ rot + cb - b, axis=1), 0.99) > 0.008:
            raise ValueError(
                "Measured geometry needs a rigid registration to the final map"
            )
        points = (coordinates(measurements)[ix] - ca) @ rot + cb
        for k, col in zip(("x", "y", "z"), points.T, strict=True):
            measurements[k][ix] = col


def export_measured_object(
    directory,
    v,
    xyz,
    registered,
    branches,
    classes,
    query,
    anchors,
    parts,
    sensor,
    open_rows,
    excluded,
    *,
    confirm_parts=False,
):
    data, frames = collect_measurements(
        v, registered, branches, classes, query, anchors, sensor, open_rows, excluded
    )
    data, terms, objects = label_measured_parts(
        data, v, registered, branches, classes, query, parts
    )
    if confirm_parts:
        previous = data["auto_apply"].copy()
        confirm_measured_parts(data, v, branches, classes, parts)
        for obj in objects:
            selected = data["instance_id"] == obj["instance_id"]
            obj["newly_confirmed_part_points"] = int(
                (selected & (data["auto_apply"] > previous)).sum()
            )
            obj["confirmed_points"] = int(data["auto_apply"][selected].sum())
    align_to_map(data, xyz, registered, branches)
    directory = Path(directory)
    directory.mkdir()
    for filename, rows in [
        ("measured-evidence.ply", data),
        ("confirmed-additions.ply", data[data["auto_apply"] > 0]),
    ]:
        PlyData([PlyElement.describe(rows, "vertex")]).write(directory / filename)
    (directory / "classes.json").write_text(
        json.dumps(terms, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (directory / "objects.json").write_text(
        json.dumps(objects, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "query": query,
        "measured": len(data),
        "confirmed": int(data["auto_apply"].sum()),
        "paired_frames": frames,
        "files": {
            p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()
        },
    }
