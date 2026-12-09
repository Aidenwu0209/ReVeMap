"""Review previously mapped shelf points using independently visible shelf cores and measured camera silhouettes."""

import numpy as np
from heavy_rgbd_camera import view_groups
from observed_segment_graph import representatives
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from shelf_boundary_review import SHELF_WORDS, WEAK_WORDS, rgbd_links, term_ids
from shelf_camera import add_dense, add_open
from view_consensus import visible


def geometry(v, previous, raw_words, classes, g):
    del raw_words
    inv = g["inverse"]
    xyz = g["xyz"]
    rgb = g["rgb"].astype("f4")
    words = v["semantic_id"]
    family = term_ids(classes, SHELF_WORDS)
    wall_ids = term_ids(classes, {"wall"})
    old = np.isin(previous, family)
    cur = np.isin(words, family)
    fixed_wall = np.isin(words, wall_ids) & np.isin(previous, wall_ids)
    eligible = (
        old
        & np.isin(words, term_ids(classes, {"wall"} | WEAK_WORDS))
        & (v["grounded_name_id"] <= 0)
    )
    if not eligible.any() or not cur.any():
        return None
    n = len(xyz)
    mass = np.bincount(inv, minlength=n)
    cnt = np.bincount(inv[cur], minlength=n)
    core = np.flatnonzero((cnt >= 1) & (cnt >= 0.66 * mass))
    if len(core) < 3:
        return None
    idx = np.flatnonzero(eligible)
    cells = np.unique(inv[idx])
    loc = np.full(n, -1, "i4")
    loc[cells] = np.arange(len(cells))
    q = xyz[cells]
    dist, at = cKDTree(xyz[core]).query(q, k=min(14, len(core)))
    core_ids = core[at]
    rgb_gap = np.abs(rgb[core_ids] - rgb[cells, None]).mean(2)
    valid = (dist > 0.012) & (dist < 0.23) & (rgb_gap < 48)
    cost = np.where(valid, dist + 0.0016 * rgb_gap, np.inf)
    best = np.argmin(cost, axis=1)
    anchor = core_ids[np.arange(len(cells)), best]
    anchor_dist = dist[np.arange(len(cells)), best]
    directions = xyz[core_ids] - q[:, None]
    directions /= np.maximum(0.001, dist[:, :, None])
    u = xyz[anchor] - q
    u /= np.maximum(0.001, np.linalg.norm(u, axis=1, keepdims=True))
    across = ((directions * u[:, None]).sum(2) < -0.30) & valid & (dist < 0.165)
    bracket = across.any(1) & (anchor_dist < 0.16)
    fixed = np.bincount(inv[fixed_wall], minlength=n)
    wall = np.flatnonzero((fixed >= 1) & (fixed >= 0.80 * mass))
    wall_like = np.zeros(len(cells), bool)
    off_plane = np.zeros(len(cells), bool)
    if len(wall) >= 15:
        ds, iw = cKDTree(xyz[wall]).query(q, k=min(28, len(wall)))
        ww = xyz[wall[iw]]
        center = ww.mean(1)
        diff = ww - center[:, None]
        val, norm = np.linalg.eigh(
            np.einsum("nki,nkj->nij", diff, diff) / diff.shape[1]
        )
        offset = np.abs(((q - center) * norm[:, :, 0]).sum(1))
        plane = (
            (ds[:, -1] < 0.39)
            & (np.sqrt(np.maximum(val[:, 0], 0)) < 0.018)
            & (val[:, 1] > 0.0011)
        )
        wall_like = plane & (offset <= 0.023)
        off_plane = plane & (offset >= 0.038)
    owner = v["instance_id"]
    positive = owner > 0
    max_owner = max(1, int(owner.max()) + 1)
    total = np.bincount(owner[positive], minlength=max_owner)
    related = np.bincount(owner[positive & cur], minlength=max_owner)
    good = (related >= 12) & (related >= 0.60 * np.maximum(total, 1))
    named = (owner[idx] > 0) & good[np.maximum(0, owner[idx])]
    viable = valid.any(1)
    accept = viable[loc[inv[idx]]] & ~(
        wall_like[loc[inv[idx]]] & ~bracket[loc[inv[idx]]]
    )
    idx = idx[accept]
    named = named[accept]
    if not len(idx):
        return None
    fields = {}
    for k, x in (
        ("owner_cell", anchor),
        ("bracket", bracket),
        ("wall_like", wall_like),
        ("off_plane", off_plane),
    ):
        v0 = np.zeros(n, x.dtype)
        v0[cells] = x
        fields[k] = v0
    return dict(
        index=idx.astype("i4"),
        cells=np.unique(inv[idx]),
        good_owner=named,
        old=old,
        **fields,
    )


def camera_shape(pixel, k, depth):
    h, w = depth.shape
    y, x = np.divmod(pixel, w)
    z = depth.ravel()[pixel].astype("f4") * 0.001

    def cloud(yy, xx):
        zz = depth[yy, xx].astype("f4") * 0.001
        return np.stack(
            ((xx - k[0, 2]) * zz / k[0, 0], (yy - k[1, 2]) * zz / k[1, 1], zz), axis=1
        )

    center = cloud(y, x)

    def derivative(dy, dx):
        lo = cloud(np.clip(y - dy, 0, h - 1), np.clip(x - dx, 0, w - 1))
        hi = cloud(np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1))
        dl = center - lo
        dh = hi - center
        choose = (np.abs(dl[:, 2]) < np.abs(dh[:, 2])) & (lo[:, 2] > 0.1)
        a = np.where(choose[:, None], dl, dh)
        return a, (np.abs(a[:, 2]) < 0.026 + 0.003 * z)

    vx, ox = derivative(0, 2)
    vy, oy = derivative(2, 0)
    normal = np.cross(vx, vy)
    scale = np.linalg.norm(normal, axis=1)
    ray = np.linalg.norm(center, axis=1)
    cosine = np.abs((normal * center).sum(1)) / np.maximum(scale * ray, 1e-9)
    return (z > 0.2) & (z < 6) & ox & oy & (scale > 8e-7) & (cosine >= 0.48)


def contour_pixels(candidate, anchor, depth):
    h, w = depth.shape
    y, x = np.divmod(candidate, w)
    ay, ax = np.divmod(anchor, w)
    dy = ay - y
    dx = ax - x
    length = np.maximum(1.0, np.hypot(dx, dy))
    uy, ux = dy / length, dx / length

    def sample(s):
        yy = np.clip(np.rint(y + s * uy).astype("i4"), 0, h - 1)
        xx = np.clip(np.rint(x + s * ux).astype("i4"), 0, w - 1)
        return yy * w + xx

    near = sample(np.minimum(4.0, length * 0.55))
    outside = sample(-5.0)
    z = depth.ravel().astype("i4")
    gap = z[outside] - z[candidate]
    foreground = (gap >= 32) & (gap <= 1100) & (z[outside] > 0)
    return near, outside, foreground


def collect(v, geo, g, registered, branches, sensor, records, excluded, tables, check):
    inv = g["inverse"]
    n = len(g["xyz"])
    cells = geo["cells"]
    needed = np.zeros(n, bool)
    needed[cells] = True
    needed[geo["owner_cell"][cells]] = True
    rgb, reps = representatives(v, g, branches)
    samples = [(r[needed[inv[r]]], poses) for r, poses in reps]
    available = set().union(*(set(a) for a in records.values()))
    frames = sorted(
        (available & set().union(*(set(p) for _, p in samples))) - set(excluded)
    )
    groups = view_groups(branches, frames)
    names = (
        "support",
        "fresh",
        "open_mask",
        "rgbd_link",
        "wall",
        "seen",
        "front",
        "contour",
    )
    sums = {k: np.zeros(n, "u2") for k in names}
    logs = {
        "eligible_frames": frames,
        "used_frames": [],
        "fresh_frames": [],
        "open_frames": [],
        "groups": 0,
        "fresh_groups": 0,
        "semantic_positive_groups": 0,
    }
    cam = AlignedSensor(sensor)
    try:
        for group in groups:
            one = {k: np.zeros(n, bool) for k in names}
            vis = False
            fv = False
            for f in group:
                dep = cam.depth(f)
                photo = cam.color(f).reshape(-1, 3)
                rr = []
                pp = []
                for inds, poses in samples:
                    if f not in poses or not len(inds):
                        continue
                    a, p = visible(
                        registered[inds], poses[f], cam, dep, photo, rgb[inds], 0
                    )
                    rr.append(inds[a])
                    pp.append(p)
                if not rr:
                    continue
                r = np.concatenate(rr)
                p = np.concatenate(pp)
                if not len(r):
                    continue
                seen, at = np.unique(inv[r], return_index=True)
                p = p[at]
                grid = np.full(n, -1, "i4")
                grid[seen] = p
                current = cells[
                    (grid[cells] >= 0) & (grid[geo["owner_cell"][cells]] >= 0)
                ]
                if not len(current):
                    continue
                pix = grid[current]
                ap = grid[geo["owner_cell"][current]]
                trusted = camera_shape(pix, cam.k, dep)
                connected = rgbd_links(
                    pix,
                    ap,
                    np.ones(len(pix), bool),
                    np.ones(len(pix), bool),
                    dep,
                    photo,
                )
                current = current[trusted & connected]
                pix = pix[trusted & connected]
                ap = ap[trusted & connected]
                if not len(current):
                    continue
                vis = True
                logs["used_frames"].append(int(f))
                one["seen"][current] = True
                one["rgbd_link"][current] = True
                inside, outside, foreground = contour_pixels(pix, ap, dep)
                pts = np.concatenate((pix, inside, ap, outside))
                nr = len(pix)
                supports = np.zeros(nr, bool)
                veto = np.zeros(nr, bool)
                edge = np.zeros(nr, bool)
                for source in ("open", "general", "indoor", "fresh"):
                    rec = records[source].get(f)
                    if rec is None:
                        continue
                    if source == "open":
                        yes, no = add_open(cam, dep.shape, pts, *rec, check)
                        logs["open_frames"].append(int(f))
                    else:
                        yes, no = add_dense(
                            cam, dep.shape, pts, *rec, tables[source], check
                        )
                    direct, inner, core, outer = np.split(yes, 4)
                    hard = no[:nr]
                    # Detect the two sides of a silhouette while keeping the projected point on a continuous measured foreground surface.
                    contour = core & inner & ~outer
                    certified = (direct & core) | (core & inner & (~hard | foreground))
                    supports |= certified
                    veto |= hard & ~direct & ~(contour & foreground)
                    edge |= contour
                    if source == "fresh":
                        one["fresh"][current[certified]] = True
                        fv = True
                        logs["fresh_frames"].append(int(f))
                    if source == "open":
                        one["open_mask"][current[certified]] = True
                one["support"][current[supports & ~veto]] = True
                one["wall"][current[veto & ~supports]] = True
                one["contour"][current[edge & ~veto]] = True
                one["front"][current[foreground]] = True
            if vis:
                logs["groups"] += 1
                logs["fresh_groups"] += int(fv)
                logs["semantic_positive_groups"] += int(one["support"].any())
                for k in names:
                    if k in ("fresh", "open_mask"):
                        one[k] &= one["support"]
                    sums[k] += one[k]
    finally:
        cam.close()
    for k in ("used_frames", "fresh_frames", "open_frames"):
        logs[k] = sorted(set(logs[k]))
    return sums, logs


def propose(v, previous, raw, g, geo, e):
    del raw
    if geo is None:
        return np.empty(0, "i4"), np.empty(0, v["semantic_id"].dtype)
    ix = geo["index"]
    cell = g["inverse"][ix]
    n = e["support"][cell]
    bad = e["wall"][cell]
    fresh = e["fresh"][cell]
    mask = e["open_mask"][cell]
    contours = e["contour"][cell]
    front = e["front"][cell]
    seen = e["seen"][cell]
    old_id = geo["good_owner"]
    bracket = geo["bracket"][cell]
    flat = geo["wall_like"][cell]
    distinct = (n >= 2) & (n >= 2 * bad + 1) & ((fresh > 0) | (mask > 0))
    # A measured front-depth step or a shelf label on two sides prevents growth into broad, flat background walls.
    anchored = (old_id | bracket) & (
        (contours >= 1) | (front >= 1) | geo["off_plane"][cell]
    )
    isolated = (front >= 2) & (contours >= 1) & (n >= 3) & (fresh >= 1)
    safe = ~flat | ((front >= 2) & (contours >= 2) & old_id)
    take = distinct & safe & (anchored | isolated) & (n >= 0.27 * np.maximum(1, seen))
    return ix[take], previous[ix][take].astype(v["semantic_id"].dtype)
