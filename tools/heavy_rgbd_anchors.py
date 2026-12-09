"""Scene-local appearance and geometry fitted to corroborated visible map anchors."""

import numpy as np
from scipy.spatial import cKDTree
from surface_graph import grouped_mode
from heavy_rgbd_camera import STRUCTURE, WEAK, OPENING


def neighborhood_features(xyz, rgb):
    tree = cKDTree(xyz)
    n = len(xyz)
    k = min(40, n)
    lo, hi = np.quantile(xyz, [0.01, 0.99], axis=0)
    axes = (xyz - lo) / np.maximum(0.18, hi - lo)
    groups = []
    for a in range(0, n, 2500):
        sl = slice(a, a + 2500)
        pt = xyz[sl]
        col = rgb[sl]
        dist, idx = tree.query(pt, k=np.arange(1, k + 1))
        pieces = [axes[sl], (xyz[sl] - lo).clip(-1, 4), col / 255.0]
        for rad in [0.09, 0.23, 0.52]:
            # Include both fine and wider 3D supports even on dense flat surfaces.
            if rad == 0.52:
                q = pt + np.array([0, 0, 0.001], dtype="f4")
                _, coarse = tree.query(
                    q, k=np.linspace(1, min(n, 150), min(n, 21), dtype=int)
                )
                near = coarse
                dd = np.linalg.norm(xyz[near] - pt[:, None], axis=2)
            else:
                near = idx
                dd = dist
            weight = np.exp(-((dd / rad) ** 2)) * (dd < rad * 1.65)
            tot = np.maximum(weight.sum(1), 1e-6)
            weight = weight / tot[:, None]
            delta = xyz[near] - pt[:, None]
            offset = np.einsum("nk,nkj->nj", weight, delta)
            delta -= offset[:, None]
            cov = np.einsum("nki,nkj,nk->nij", delta, delta, weight, optimize=True)
            ev, vec = np.linalg.eigh(cov)
            ev = np.maximum(ev, 0)
            shape = ev / np.maximum(ev.sum(1)[:, None], 1e-6)
            avg = np.einsum("nk,nkj->nj", weight, rgb[near])
            var = np.einsum("nk,nkj->nj", weight, (rgb[near] - avg[:, None]) ** 2)
            pieces.extend(
                [
                    shape,
                    np.abs(vec[:, :, 0]),
                    offset / rad,
                    avg / 255.0,
                    np.sqrt(np.maximum(0, var)) / 128.0,
                    (col - avg) / 128.0,
                ]
            )
        groups.append(np.column_stack(pieces).astype("f4"))
    return np.vstack(groups)


def class_properties(cl, native):
    native = {w.strip().casefold() for w in native}
    width = max(map(int, cl)) + 1
    names = [cl.get(str(k), "").strip().casefold() for k in range(width)]
    return {
        key: np.array([fn(w) for w in names], bool)
        for key, fn in {
            "weak": lambda w: w in WEAK,
            "struct": lambda w: w in STRUCTURE,
            "opening": lambda w: w in OPENING,
            "free": lambda w: w not in native and w not in WEAK,
            "generic": lambda w: w in WEAK
            or w in {"otherfurniture", "other furniture", "furniture"},
        }.items()
    }


def original_words(vertices, classes, native):
    if not native:
        return np.full(len(vertices), -1, "i4")
    code = {v.strip().casefold(): int(k) for k, v in classes.items()}
    normalized = {
        "refridgerator": "refrigerator",
        "shower curtain": "showercurtain",
        "other furniture": "otherfurniture",
    }
    lut = np.full(max(map(int, native)) + 1, -1, "i4")
    for k, v in native.items():
        s = v.strip().casefold()
        if s not in WEAK:
            lut[int(k)] = code.get(s, code.get(normalized.get(s, ""), -1))
    src = vertices["native_source_semantic_id"]
    ok = (src >= 0) & (src < len(lut))
    out = np.full(len(src), -1, "i4")
    out[ok] = lut[src[ok]]
    return out


def floor_geometry(xyz, rgb, anchor, floor):
    flag = np.zeros(len(xyz), bool)
    vertical = np.zeros_like(flag)
    seeds = xyz[anchor & (floor)]
    if len(seeds) < 70:
        return flag, vertical
    rng = np.random.default_rng(41)
    pts = seeds[rng.choice(len(seeds), min(5000, len(seeds)), replace=False)]
    triples = pts[rng.integers(len(pts), size=(220, 3))]
    vec = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    norm = np.linalg.norm(vec, axis=1)
    sel = norm > 0.04
    if not sel.any():
        return flag, vertical
    normal = vec[sel] / norm[sel, None]
    offset = np.einsum("ni,ni->n", triples[sel, 0], normal)
    dist = np.abs(pts @ normal.T - offset)
    i = (dist < 0.04).sum(0).argmax()
    keep = pts[dist[:, i] < 0.045]
    if len(keep) < max(35, 0.22 * len(pts)):
        return flag, vertical
    center = keep.mean(0)
    _, _, vt = np.linalg.svd(keep - center, full_matrices=False)
    axis = vt[-1]
    height = np.abs((xyz - center) @ axis)
    tree = cKDTree(xyz)
    for a in range(0, len(xyz), 2500):
        sl = slice(a, a + 2500)
        dd, near = tree.query(xyz[sl], k=np.arange(1, min(18, len(xyz)) + 1))
        wt = np.exp(-((dd / 0.09) ** 2))
        wt /= wt.sum(1)[:, None]
        v = xyz[near] - np.einsum("nk,nkj->nj", wt, xyz[near])[:, None]
        ev, vec = np.linalg.eigh(np.einsum("nki,nkj,nk->nij", v, v, wt, optimize=True))
        planar = (ev[:, 0] < 0.24 * ev[:, 1]) & (ev[:, 1] > 0.00005)
        dot = np.abs(vec[:, :, 0] @ axis)
        flag[sl] = planar & (dot > 0.83) & (height[sl] < 0.065)
        vertical[sl] = planar & (dot < 0.32) & (height[sl] > 0.075)
    return flag, vertical


def anchored_model(v, cl, native, sc):
    from sklearn.ensemble import ExtraTreesClassifier


    iv = sc["inverse"]
    xyz = sc["xyz"]
    rgb = sc["rgb"]
    n = len(xyz)
    K = max(map(int, cl)) + 1
    old, count = grouped_mode(iv, v["semantic_id"], n)
    oxy = count / sc["occupancy"]
    source = original_words(v, cl, native)
    valid = source >= 0
    raw, nr = grouped_mode(iv[valid], source[valid], n)
    share = nr / np.maximum(np.bincount(iv[valid], minlength=n), 1)
    anchor = (old == raw) & (share >= 0.82) & (oxy >= 0.83) & (nr >= 1)
    extra = (
        (sc["term"] == old)
        & (sc["votes"] >= 2)
        & (sc["share"] > 0.85)
        & (sc["prob"] >= 0.70)
        & (oxy > 0.9)
    )
    anchor |= extra
    props = class_properties(cl, native.values())
    anchor &= ~props["weak"][old]
    tree = cKDTree(xyz)
    local = np.zeros(n, "i4")
    fraction = np.zeros(n, "f4")
    neigh = np.zeros(n, "u1")
    rival = np.zeros(n, "f4")
    for a in range(0, n, 2300):
        sl = slice(a, a + 2300)
        dd, near = tree.query(xyz[sl], k=np.arange(1, min(34, n) + 1))
        color = np.abs(rgb[near] - rgb[sl, None]).mean(2)
        ok = (dd > 0.001) & (dd < 0.21) & (color < 48) & anchor[near]
        wt = np.exp(-((dd / 0.10) ** 2) - (color / 27) ** 2) * ok * oxy[near]
        hist = np.bincount(
            (np.arange(len(dd))[:, None] * K + old[near]).ravel(),
            wt.ravel(),
            minlength=len(dd) * K,
        ).reshape(len(dd), K)
        win = hist.argmax(1)
        tot = hist.sum(1)
        peak = hist[np.arange(len(dd)), win]
        local[sl] = win
        fraction[sl] = peak / np.maximum(tot, 0.0001)
        neigh[sl] = (ok & (old[near] == win[:, None]) & (dd < 0.13)).sum(1)
        rival[sl] = hist[np.arange(len(dd)), old[sl]] / np.maximum(tot, 0.0001)
    f = np.array(
        [s.strip().lower() == "floor" for s in (cl.get(str(i), "") for i in range(K))]
    )
    on, up = floor_geometry(xyz, rgb, anchor, f[old])
    feat = neighborhood_features(xyz, rgb)
    fold = (
        np.floor((xyz - xyz.min(0)) / 0.39).astype("i8") @ np.array([17, 7, 13])
    ) % 3
    rng = np.random.default_rng(128)
    term = np.zeros(n, "i4")
    strength = np.zeros(n, "f4")
    margin = np.zeros(n, "f4")
    for k in range(3):
        choose = anchor & (fold != k)
        indices = []
        for val in np.unique(old[choose]):
            ids = np.flatnonzero(choose & (old == val))
            if len(ids) >= 15:
                indices.extend(rng.choice(ids, min(len(ids), 2200), replace=False))
        if len(indices) < 80 or len(np.unique(old[indices])) < 2:
            continue
        model = ExtraTreesClassifier(
            n_estimators=48,
            max_depth=22,
            min_samples_leaf=3,
            max_features=0.70,
            random_state=128 + k,
            n_jobs=1,
        )
        model.fit(feat[indices], old[indices])
        test = np.flatnonzero(fold == k)
        for a in range(0, len(test), 14000):
            sel = test[a : a + 14000]
            pr = model.predict_proba(feat[sel])
            best = pr.argmax(1)
            top = pr[np.arange(len(sel)), best]
            term[sel] = model.classes_[best]
            strength[sel] = top
            margin[sel] = top - np.partition(pr, -2, axis=1)[:, -2]
    return dict(
        local=local,
        purity=fraction,
        neighbors=neigh,
        rival=rival,
        tree=term,
        strength=strength,
        margin=margin,
        floor_plane=on,
        wall_plane=up,
        anchor_count=np.array([anchor.sum()]),
    )
