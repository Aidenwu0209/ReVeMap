"""Refine aligned RGB-D masks without generating new semantic names or map owners."""

import cv2
import numpy as np


def refine_masks(depth, color, semantic, instance, confidence, protected=()):
    """Return semantic, instance, confidence and view-local surface component images.

    Depth is in millimetres. A barrier separates depth jumps and original mask
    edges. Only the stable interiors seed components. In the border band,
    prefer the original label unless a competing surface clearly fits better.
    ID zero in the component image is an abstention, not a new instance.
    """
    if (
        depth.ndim != 2
        or color.shape != depth.shape + (3,)
        or any(v.shape != depth.shape for v in (semantic, instance, confidence))
    ):
        raise ValueError("Aligned RGB-D masks required")
    h, w = depth.shape
    if any(a.dtype.kind not in "iu" or np.min(a) < 0 for a in (semantic, instance)):
        raise ValueError("Nonnegative integer frame labels required")
    if any(a.dtype not in (np.uint8, np.uint16) for a in (semantic, instance)):
        # OpenCV morphology needs a compact image type. Preserve arbitrary
        # original IDs in small reverse lookups, including missing label 0.
        def compact(x):
            keys = np.union1d(np.zeros(1, x.dtype), x)
            if len(keys) > 65536:
                raise ValueError("Too many distinct labels in one mask")
            return keys, np.searchsorted(keys, x).astype("u2")

        sk, sw = compact(semantic)
        ik, iw = compact(instance)
        a, b, c, comp = refine_masks(
            depth, color, sw, iw, confidence, np.flatnonzero(np.isin(sk, protected))
        )
        return sk[a], ik[b], c, comp
    k = np.ones((3, 3), np.uint8)
    valid = (depth >= 200) & (depth <= 6000)
    edge = (cv2.erode(instance, k) != cv2.dilate(instance, k)) | (
        cv2.erode(semantic, k) != cv2.dilate(semantic, k)
    )
    stable = (cv2.dilate(depth, k) - cv2.erode(depth, k)) <= (22 + 0.008 * depth)
    interior = valid & ~edge & stable & (semantic > 0) & (confidence >= 0.38)
    _, comp, stats, _ = cv2.connectedComponentsWithStats(
        interior.astype("u1"), connectivity=4
    )
    comp[stats[comp, cv2.CC_STAT_AREA] < 12] = 0
    region = valid & (comp == 0) & (cv2.dilate(edge.astype("u1"), k) != 0)
    y, x = np.where(region)
    a, b, c = semantic.copy(), instance.copy(), confidence.copy()
    if not len(y):
        return a, b, c, comp
    p = y * w + x
    dep = depth.ravel().astype("f4")
    rgb = color.reshape(-1, 3)
    lab = semantic.ravel().astype("u4") * 65536 + instance.ravel()
    core = comp.ravel()
    own = np.full(len(p), 1e5, "f4")
    best = own.copy()
    winner = p.copy()
    ref = rgb[p].astype("i2")
    z = dep[p]
    for dy, dx in (
        (0, 2),
        (0, -2),
        (2, 0),
        (-2, 0),
        (3, 3),
        (-3, 3),
        (3, -3),
        (-3, -3),
    ):
        j = np.clip(y + dy, 0, h - 1) * w + np.clip(x + dx, 0, w - 1)
        dz = np.abs(dep[j] - z)
        dc = np.abs(ref - rgb[j]).sum(axis=1, dtype="f4")
        cost = dz / (14 + 0.005 * z) + dc / 66
        cost[(core[j] == 0) | (dz > 24 + 0.008 * z) | (dc > 112)] = 1e5
        own = np.where(lab[j] == lab[p], np.minimum(cost, own), own)
        win = cost < best
        best[win] = cost[win]
        winner[win] = j[win]
    same = lab[winner] == lab[p]
    accept = (best < 1.48) & (
        same
        | ((best + 0.65 < own) & (best < 0.91) & (confidence.ravel()[winner] >= 0.55))
    )
    if len(protected):
        guard = np.isin(semantic.ravel(), protected)
        accept &= same | ~(guard[winner] | guard[p])
    a.ravel()[p[accept]] = semantic.ravel()[winner[accept]]
    b.ravel()[p[accept]] = instance.ravel()[winner[accept]]
    c.ravel()[p[accept]] = np.minimum(0.94, confidence.ravel()[winner[accept]])
    comp.ravel()[p[accept]] = core[winner[accept]]
    return a, b, c, comp


def votes(regions, labels, confidence, words, owners, anchor, free):
    """Match a 2D region to one existing map owner using trusted same-name anchors."""
    ok = anchor & (regions > 0) & (words == labels) & (confidence >= 0.48)
    if not np.any(ok):
        return np.empty(0, "i4"), np.empty(0, "i4")
    # Pack observed pairs only so sparse IDs cannot create a giant dense histogram.
    selected, compact = np.unique(regions[ok], return_inverse=True)
    keys = (compact.astype("i8") << 32) + owners[ok]
    pairs, count = np.unique(keys, return_counts=True)
    reg = pairs >> 32
    order = np.lexsort((-count, reg))
    win = order[np.r_[True, np.diff(reg[order]) != 0]]
    total = np.bincount(reg, weights=count)
    win = win[(count[win] >= 6) & (count[win] >= 0.80 * total[reg[win]])]
    if not len(win):
        return np.empty(0, "i4"), np.empty(0, "i4")
    keys = selected[reg[win]]
    indexes = np.minimum(np.searchsorted(keys, regions), len(keys) - 1)
    out = np.where(keys[indexes] == regions, pairs[win[indexes]] & 0xFFFFFFFF, 0)
    j = np.flatnonzero(free & (out > 0) & (confidence >= 0.56))
    return j, out[j]


def consensus(votes_by_group, min_groups=2):
    """One vote per baseline group. Reject disagreement within or across groups."""
    if not votes_by_group:
        return np.empty(0, "i8"), np.empty(0, "i8")
    entries = np.unique(np.concatenate(votes_by_group))
    if not len(entries):
        return np.empty(0, "i8"), np.empty(0, "i8")
    keys, count = np.unique(entries >> 16, return_counts=True)
    vertices = keys >> 24
    disputed = (
        np.r_[False, vertices[1:] == vertices[:-1]]
        | np.r_[vertices[1:] == vertices[:-1], False]
    )
    take = ~disputed & (count >= min_groups)
    return keys[take], count[take]


LOCK = {
    "door",
    "monitor",
    "table",
    "desk",
    "laptop",
    "computer",
    "keyboard",
    "mouse",
    "screen",
    "printer",
    "projector",
    "floor",
    "robot",
}


def wide_consensus(batches, min_groups=2):
    """Count distinct views for sparse IDs without packing into a fixed bit budget."""
    if not batches:
        return tuple(np.empty(0, "i8") for _ in range(4))
    observed = np.unique(np.concatenate(batches), axis=0)
    keys, count = np.unique(observed[:, :3], axis=0, return_counts=True)
    vertices = keys[:, 0]
    repeated = np.flatnonzero(vertices[1:] == vertices[:-1])
    keep = count >= min_groups
    keep[repeated] = False
    keep[repeated + 1] = False
    return (*keys[keep].T, count[keep])


def norm(name):
    return name.lower().replace("refridgerator", "refrigerator").replace(" ", "")


def refine_map(v, classes, n, reg, branches, sensor, cache, frames, native, poses=None):
    """Project raw and refined RGB-D masks onto existing, unowned map vertices.

    v is the original vertex table, classes and native map IDs to display names.
    n counts registered input vertices. reg and branches contain registered XYZ
    and (begin, end, {frame: camera_to_world}) streams respectively. Cache.read
    returns aligned RGB, millimetre depth and mask arrays. Optional primary poses
    replace individual cameras after grouping for a paired comparison.

    Return ({mode: (semantic_ids, instance_ids)}, audit), where audit rows hold
    frame number, changed mask pixels, changed names, raw votes and refined votes.
    """
    from contextlib import closing

    from heavy_rgbd_camera import view_groups
    from render_observed_camera import AlignedSensor
    from scipy.spatial import cKDTree
    from view_consensus import visible

    if not 0 < n <= len(v) or len(reg) != n:
        raise ValueError("Registration length mismatch")
    if not branches:
        raise ValueError("At least one camera stream is required")
    c = classes
    patches = poses
    branches = [(l, h, dict(mapping)) for l, h, mapping in branches]
    p = v[:n]
    w = p["semantic_id"]
    i = p["instance_id"]
    groups = view_groups(branches, frames)
    idx = {norm(a): int(b) for b, a in c.items()}
    native_lookup = {int(k): idx.get(norm(a), 0) for k, a in native.items()}
    cv = None
    if all(0 <= k < 65536 for k in native_lookup):
        cv = np.zeros(65536, "i4")
        cv[list(native_lookup)] = list(native_lookup.values())
    lock = [int(k) for k, a in native.items() if norm(a) in LOCK]
    bg = np.isin(w, [idx[k] for k in ("wall", "unknown", "unlabeled") if k in idx])
    permitted = np.array(
        [
            int(k)
            for k, a in c.items()
            if norm(a) not in LOCK | {"wall", "unknown", "unlabeled"}
        ]
    )
    anchor = (i > 0) & np.isin(w, permitted) & (p["grounded_name_id"] == 0)
    free = (i <= 0) & (p["grounded_name_id"] == 0) & (bg | np.isin(w, permitted))
    near = np.zeros(n, "i4")
    dist = np.full(n, np.inf, "f4")
    for l, h, _ in branches:
        a = l + np.flatnonzero(anchor[l:h])
        q = l + np.flatnonzero(free[l:h])
        if not len(a):
            continue
        d, j = cKDTree(reg[a]).query(reg[q], distance_upper_bound=0.097)
        hit = np.isfinite(d)
        dist[q[hit]] = d[hit]
        near[q[hit]] = a[j[hit]]
    free &= np.isfinite(dist)
    rgb = np.column_stack([p[t] for t in ["red", "green", "blue"]])
    sample = free.copy()
    sample[np.flatnonzero(anchor)[::3]] = True
    obs = [
        (np.arange(l, h, dtype="i4")[sample[l:h]], poses) for l, h, poses in branches
    ]
    obs = [(q, reg[q], rgb[q], poses) for q, poses in obs if len(q)]
    packets = [[], []]
    audit = []
    if patches is not None:
        branches[0][-1].update(patches)
    wide = (
        n >= 2**23
        or i.max(initial=0) >= 65536
        or w.max(initial=0) >= 256
        or len(groups) >= 65536
    )
    MODES = ["original", "clean", "conservative"]
    with closing(AlignedSensor(sensor)) as cam:
        for group, fs in enumerate(groups):
            for f in fs:
                d = cache.read(f)
                a = d["semantic"]
                b = d["instance"]
                cc = d["confidence"]
                r, j, conf, surf = refine_masks(d["depth"], d["color"], a, b, cc, lock)
                photo = d["color"].reshape(-1, 3)
                row = [
                    int(f),
                    int(((r != a) | (b != j)).sum()),
                    int((r != a).sum()),
                    0,
                    0,
                ]
                for q, xyz, col, stream in obs:
                    if f not in stream:
                        continue
                    loc, px = visible(xyz, stream[f], cam, d["depth"], photo, col, 0)
                    u = q[loc]
                    if not free[u].any():
                        continue
                    # Original masks are grouped by the (semantic, instance) pair. Refined ones use surface IDs.
                    for mode, (regions, sems, cf) in enumerate(
                        [
                            (
                                a.ravel()[px].astype("i8") * (int(b.max()) + 1)
                                + b.ravel()[px],
                                a,
                                cc,
                            ),
                            (surf.ravel()[px], r, conf),
                        ]
                    ):
                        frame_words = sems.ravel()[px]
                        if cv is None or frame_words.dtype.itemsize > 2:
                            vocab, inv = np.unique(frame_words, return_inverse=True)
                            labels = np.array(
                                [native_lookup.get(int(k), 0) for k in vocab], "i8"
                            )[inv]
                        else:
                            labels = cv[frame_words]
                        loc2, owner = votes(
                            regions,
                            labels,
                            cf.ravel()[px],
                            w[u],
                            i[u],
                            anchor[u],
                            free[u],
                        )
                        cand = u[loc2]
                        lab = labels[loc2]
                        good = (
                            (owner == i[near[cand]])
                            & (lab == w[near[cand]])
                            & ((w[cand] == lab) | bg[cand])
                        )
                        if np.any(good):
                            if wide:
                                codes = np.column_stack(
                                    (
                                        cand[good],
                                        owner[good],
                                        lab[good],
                                        np.full(good.sum(), group, "i8"),
                                    )
                                )
                            else:
                                codes = (
                                    (cand[good].astype("i8") << 40)
                                    + (owner[good] << 24)
                                    + (lab[good].astype("i8") << 16)
                                    + group
                                )
                            packets[mode].append(codes)
                            row[3 + mode] += int(good.sum())
                audit.append(row)
    stats = {}
    for k, batches in enumerate(packets):
        if wide:
            jj, owner, lab, num = wide_consensus(batches)
        else:
            keys, num = consensus(batches)
            jj = keys >> 24
            owner = (keys >> 8) & 65535
            lab = keys & 255
        for mode in [MODES[0]] if not k else MODES[1:]:
            same = w[jj] == lab
            keep = (dist[jj] <= 0.085) & (same | ((num >= 3) & (dist[jj] <= 0.055)))
            if mode == "conservative":
                keep &= same & (num >= 3) & (dist[jj] <= 0.065)
            idx2 = jj[keep]
            words = v["semantic_id"].copy()
            ids = v["instance_id"].copy()
            words[idx2] = lab[keep]
            ids[idx2] = owner[keep]
            stats[mode] = (words, ids)
    return stats, audit


def surface_filter(v, classes, reg, branches, words, owners):
    """Reject propagation across foreground/background discontinuities.

    Fit a plane to the original background farther than 6 cm from a candidate.
    Require both local material support and separation from that plane. A
    second mode also accepts a strong material edge on the same plane.
    Existing names and owners are never erased by a rejected edit.
    """
    from scipy.spatial import cKDTree

    n = len(reg)
    initial = v["semantic_id"][:n]
    previous = v["instance_id"][:n]
    rgb = np.column_stack([v[t][:n] for t in ("red", "green", "blue")]).astype("f4")
    locked = [int(k) for k, a in classes.items() if norm(a) in LOCK]
    back = [
        int(k)
        for k, a in classes.items()
        if norm(a) in {"unknown", "wall", "unlabeled"}
    ]
    admissible = (previous <= 0) & (owners[:n] > 0) & (v["grounded_name_id"][:n] == 0)
    admissible &= (~np.isin(initial, locked)) & (~np.isin(words[:n], locked))
    same = initial == words[:n]
    admissible &= same | np.isin(initial, back)
    plane = np.zeros(n, bool)
    color = plane.copy()
    for lo, hi, _ in branches:
        idx = lo + np.flatnonzero(admissible[lo:hi])
        if not len(idx):
            continue
        # Support must come from unmodified vertices of the proposed object.
        for own in np.unique(owners[idx]):
            ids = idx[owners[idx] == own]
            refs = lo + np.flatnonzero(previous[lo:hi] == own)
            if len(refs) < 6:
                continue
            d, nn = cKDTree(reg[refs]).query(reg[ids], k=6)
            nn = refs[nn]
            agree = (initial[nn] == words[ids, None]) & (d < 0.065)
            obj = np.median(np.abs(rgb[nn] - rgb[ids, None, :]).sum(axis=2), axis=1)
            useful = (agree.sum(axis=1) >= 4) & (obj < 76)
            pres = ids[same[ids] & useful]
            plane[pres] = color[pres] = True
            take = ~same[ids] & useful
            ids = ids[take]
            obj = obj[take]
            if not len(ids):
                continue
            for old in np.unique(initial[ids]):
                subset = initial[ids] == old
                targets = ids[subset]
                region = lo + np.flatnonzero(initial[lo:hi] == old)
                if len(region) < 18:
                    continue
                tree = cKDTree(reg[region])
                for j, k in enumerate(targets):
                    nb = region[
                        np.asarray(tree.query_ball_point(reg[k], 0.21), dtype="i4")
                    ]
                    radius = np.linalg.norm(reg[nb] - reg[k], axis=1)
                    nb = nb[radius > 0.060]
                    if len(nb) < 18:
                        continue
                    cloud = reg[nb].astype("f8")
                    coord = cloud - cloud.mean(axis=0)
                    ev, vec = np.linalg.eigh(coord.T @ coord / len(nb))
                    if ev[1] < 0.0003:
                        continue
                    normvec = vec[:, 0]
                    offset = (cloud - reg[k]) @ normvec
                    spread = np.median(np.abs(offset - np.median(offset)))
                    gap = abs(np.median(offset))
                    separate = gap > max(0.016, 2.5 * spread)
                    bg = np.median(np.abs(rgb[nb] - rgb[k]).sum(axis=1))
                    plane[k] = separate
                    color[k] = separate or (bg > 80 and bg - obj[subset][j] > 49)
    out = {}
    for key, sel in [("geometric", plane), ("supported", color)]:
        w = v["semantic_id"].copy()
        i = v["instance_id"].copy()
        use = np.flatnonzero(sel)
        w[use] = words[use]
        i[use] = owners[use]
        out[key] = (w, i)
    return out
