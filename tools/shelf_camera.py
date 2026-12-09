"""Project raw masks onto the candidate boundary using measured depth and independently located cameras."""

import numpy as np
from heavy_rgbd_camera import view_groups
from observed_segment_graph import representatives
from render_observed_camera import AlignedSensor
from shelf_boundary_review import SHELF_WORDS, rgbd_links
from view_consensus import visible

RIVALS = {
    "wall",
    "cabinet",
    "door",
    "window",
    "curtain",
    "bed",
    "sofa",
    "table",
    "picture",
    "chair",
    "floor",
    "ceiling",
}


def add_dense(cam, depth_shape, pix, path, hsh, mapping, checker):
    with np.load(checker(path, hsh), allow_pickle=False) as z:
        lab, pr = z["labels"], z["prob"]
    y, x = np.divmod(pix, depth_shape[1])
    h, w = lab.shape[1:]
    yy = np.minimum(y * h // depth_shape[0], h - 1)
    xx = np.minimum(x * w // depth_shape[1], w - 1)
    top = lab[0, yy, xx]
    p = pr[0, yy, xx].astype("i2")
    gap = p - pr[1, yy, xx].astype("i2")
    shelf = np.isin(top, mapping[0]) & (p >= 117) & (gap >= 17)
    veto = np.isin(top, mapping[1]) & (p >= 179) & (gap >= 45)
    return shelf, veto


def add_open(cam, depth_shape, pix, path, ref, check):
    with np.load(check(path, ref), allow_pickle=False) as data:
        h, w = map(int, data["shape"])
        terms = data["terms"]
        scores = data["scores"]
        packed = data["masks"]
        if (h, w) != cam.color_shape:
            raise ValueError("Open-mask resolution differs from registered sensor")
        y, x = np.divmod(pix, depth_shape[1])
        if not cam.aligned:
            y, x = (
                np.rint(cam.my[y, x]).astype("i4"),
                np.rint(cam.mx[y, x]).astype("i4"),
            )
        y = np.clip(y, 0, h - 1)
        x = np.clip(x, 0, w - 1)
        yes = np.zeros(len(x), bool)
        rival = np.zeros(len(x), bool)
        for i, (term, conf) in enumerate(zip(terms, scores)):
            t = str(term).strip().casefold()
            if t not in SHELF_WORDS | RIVALS or conf < (
                0.28 if t in SHELF_WORDS else 0.45
            ):
                continue
            # A whole-pixel cross inside the mask discards unstable one-pixel rims.
            hit = np.ones(len(x), bool)
            for dy, dx in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                ix = np.clip(y + dy, 0, h - 1) * w + np.clip(x + dx, 0, w - 1)
                hit &= ((packed[i, ix // 8] >> (7 - ix % 8)) & 1) != 0
            if t in SHELF_WORDS:
                yes |= hit
            else:
                rival |= hit
    return yes, rival


def collect(
    vertices, geo, g, registered, branches, sensor, records, exclude, mappings, check
):
    n = len(g["xyz"])
    inv = g["inverse"]
    needed = np.zeros(n, bool)
    needed[geo["cells"]] = True
    needed[geo["owner_cell"][geo["cells"]]] = True
    rgb, reps = representatives(vertices, g, branches)
    selected = [(rr[needed[inv[rr]]], ps) for rr, ps in reps]
    poses = set().union(*(set(p) for _, p in selected))
    all_frames = sorted(
        set().union(*(set(r) for r in records.values())) & poses - set(exclude)
    )
    groups = view_groups(branches, all_frames)
    totals = {
        k: np.zeros(n, "u2")
        for k in ("support", "wall", "fresh", "open_mask", "rgbd_link", "seen")
    }
    logs = {
        "eligible_frames": all_frames,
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
            one = {k: np.zeros(n, bool) for k in totals}
            contributing = False
            new_visible = False
            for f in group:
                dep = cam.depth(f)
                photo = cam.color(f).reshape(-1, 3)
                rr_list = []
                pi_list = []
                for rr, ps in selected:
                    if f not in ps or not len(rr):
                        continue
                    at, pi = visible(registered[rr], ps[f], cam, dep, photo, rgb[rr], 0)
                    rr_list.append(rr[at])
                    pi_list.append(pi)
                if not rr_list:
                    continue
                i = np.concatenate(rr_list)
                px = np.concatenate(pi_list)
                if not len(i):
                    continue
                cells, pos = np.unique(inv[i], return_index=True)
                px = px[pos]
                allow = np.zeros(n, bool)
                allow[cells] = True
                pixel = np.zeros(n, "i4")
                pixel[cells] = px
                take = geo["cells"][allow[geo["cells"]]]
                if not len(take):
                    continue
                contributing = True
                logs["used_frames"].append(int(f))
                t_anchor = geo["owner_cell"][take]
                link = rgbd_links(
                    pixel[take],
                    pixel[t_anchor],
                    allow[take],
                    allow[t_anchor],
                    dep,
                    photo,
                )
                one["rgbd_link"][take[link]] = True
                # Count semantic conflicts explicitly. The projection must agree with measured sensor depth and RGB.
                local_yes = np.zeros(len(take), bool)
                local_veto = np.zeros(len(take), bool)
                pxt = pixel[take]
                for source in ("open", "general", "indoor", "fresh"):
                    rec = records[source].get(f)
                    if rec is None:
                        continue
                    if source == "open":
                        yes, no = add_open(cam, dep.shape, pxt, *rec, check)
                        logs["open_frames"].append(int(f))
                    else:
                        yes, no = add_dense(
                            cam, dep.shape, pxt, *rec, mappings[source], check
                        )
                    if source == "fresh":
                        logs["fresh_frames"].append(int(f))
                        new_visible = True
                        one["fresh"][take[yes]] = True
                    if source == "open":
                        one["open_mask"][take[yes]] = True
                    local_yes |= yes
                    local_veto |= no
                one["support"][take[local_yes & ~local_veto]] = True
                one["wall"][take[local_veto & ~local_yes]] = True
                one["seen"][take] = True
            if contributing:
                logs["groups"] += 1
                logs["fresh_groups"] += int(new_visible)
                logs["semantic_positive_groups"] += int(one["support"].any())
                for k in totals:
                    if k in ("fresh", "open_mask"):
                        one[k] &= one["support"]
                    totals[k] += one[k]
    finally:
        cam.close()
    for k in ("used_frames", "fresh_frames", "open_frames"):
        logs[k] = sorted(set(logs[k]))
    return totals, logs
