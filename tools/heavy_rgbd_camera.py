"""Map independent RGB predictions onto measured surfaces, with one ballot per physical viewpoint."""

import numpy as np
import cv2
from view_consensus import visible

WEAK = {"unknown", "unlabeled", "unlabelled", "void", "unclassified", ""}
STRUCTURE = {"wall", "floor", "ceiling"}
OPENING = {"door", "window", "curtain", "showercurtain", "shower curtain", "blinds"}
ALIASES = {
    "windowpane": "window",
    "painting": "picture",
    "bookcase": "bookshelf",
    "shelf": "bookshelf",
    "wardrobe": "cabinet",
    "chest of drawers": "cabinet",
    "armchair": "chair",
    "swivel chair": "chair",
    "coffee table": "table",
    "countertop": "counter",
    "television receiver": "television",
    "crt screen": "monitor",
    "screen": "monitor",
    "ashcan": "trash bin",
    "shower curtain": "showercurtain",
    "blind": "blinds",
    "screen door": "door",
}


def word_lookup(model_names, classes):
    vocab = {str(w).strip().casefold(): int(i) for i, w in classes.items()}
    out = np.full(max(map(int, model_names)) + 1, -1, "i4")
    for k, name in model_names.items():
        raw = name.strip().casefold()
        for w in [raw, ALIASES.get(raw, "")]:
            if w and w in vocab and w not in WEAK:
                out[int(k)] = vocab[w]
                break
    return out


def voxel_grid(vertices, step=0.04):
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype("f4")
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    cells = np.floor((xyz - xyz.min(0)) / step).astype("i8")
    dims = cells.max(0) + 1
    if float(np.prod(dims.astype("f8"))) >= np.iinfo("i8").max:
        raise ValueError("Unrepresentable voxel extent")
    flat = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    keys, iv = np.unique(flat, return_inverse=True)
    iv = iv.ravel().astype("i4")
    ct = np.bincount(iv)

    def mean(a):
        return np.column_stack([np.bincount(iv, weights=x) / ct for x in a.T]).astype(
            "f4"
        )

    return xyz, rgb, iv, mean(xyz), mean(rgb), ct


def view_groups(branches, frames):
    groups = []
    centres = []
    for f in frames:
        pose = next((p[f] for _, _, p in branches if f in p), None)
        if pose is None:
            continue
        p = np.asarray(pose)[:3, 3]
        if centres:
            ds = np.linalg.norm(np.asarray(centres) - p, axis=1)
            i = int(ds.argmin())
            if ds[i] < 0.12:
                groups[i].append(f)
                continue
        centres.append(p)
        groups.append([f])
    return groups


def project_ballots(
    vertices, registered, branches, cam, frames, masks, model_names, classes
):
    xyz, rgb, iv, centers, colors, counts = voxel_grid(vertices)
    lut = word_lookup(model_names, classes)
    allcodes = np.unique(lut[lut >= 0])
    n = len(centers)
    width = len(allcodes)
    if not width:
        return dict(
            inverse=iv,
            xyz=centers,
            rgb=colors,
            occupancy=counts.astype("i4"),
            term=np.full(n, min(map(int, classes)), "i4"),
            votes=np.zeros(n, "u1"),
            seen=np.zeros(n, "u1"),
            share=np.zeros(n, "f4"),
            prob=np.zeros(n, "f4"),
        )
    score = np.zeros((n, width), "u2")
    hits = np.zeros((n, width), "u1")
    seen = np.zeros(n, "u1")
    reps = []
    deviation = np.linalg.norm(xyz - centers[iv], axis=1) + 0.00028 * np.abs(
        rgb.astype("f4") - colors[iv]
    ).mean(1)
    for lo, hi, poses in branches:
        sub = iv[lo:hi]
        order = np.lexsort((deviation[lo:hi], sub))
        rr = lo + order[np.r_[True, sub[order][1:] != sub[order][:-1]]]
        reps.append((rr, poses))
    groups = view_groups(branches, frames)
    kernel = np.ones((3, 3), "u1")
    for group in groups:
        best = np.zeros(n, "u1")
        winner = np.full(n, -1, "i4")
        for f in group:
            dep = cam.depth(f)
            photo = cam.color(f).reshape(-1, 3)
            ll, prob = masks(f)
            first = ll[0]
            p = prob[0].astype("i2")
            margin = p - prob[1].astype("i2")
            interior = cv2.erode(first, kernel) == cv2.dilate(first, kernel)
            for rr, poses in reps:
                if f not in poses:
                    continue
                local, px = visible(
                    registered[rr], poses[f], cam, dep, photo, rgb[rr], 0
                )
                if not len(local):
                    continue
                y, x = np.divmod(px, dep.shape[1])
                yy = np.minimum(first.shape[0] - 1, y * first.shape[0] // dep.shape[0])
                xx = np.minimum(first.shape[1] - 1, x * first.shape[1] // dep.shape[1])
                term = lut[first[yy, xx]]
                cell = iv[rr[local]]
                quality = np.clip(
                    p[yy, xx] - (~interior[yy, xx]).astype("i2") * 35, 0, 255
                )
                ok = (
                    (term >= 0)
                    & (quality >= 118)
                    & (margin[yy, xx] >= 26)
                    & (quality > best[cell])
                )
                ids = cell[ok]
                winner[ids] = np.searchsorted(allcodes, term[ok])
                best[ids] = quality[ok]
        ix = np.flatnonzero(winner >= 0)
        w = winner[ix]
        hits[ix, w] += 1
        score[ix, w] += best[ix].astype("u2")
        seen[ix] += 1
    top = score.argmax(1)
    mass = score.sum(1)
    top_mass = score[np.arange(n), top]
    return dict(
        inverse=iv,
        xyz=centers,
        rgb=colors,
        occupancy=counts.astype("i4"),
        term=allcodes[top].astype("i4"),
        votes=hits[np.arange(n), top],
        seen=seen,
        share=(top_mass / np.maximum(1, mass)).astype("f4"),
        prob=(
            top_mass / (255 * np.maximum(1, hits[np.arange(n), top]).astype("f4"))
        ).astype("f4"),
    )


def select_views(poses, eligible, count):
    if not eligible:
        return []
    eligible = sorted(eligible)
    if len(eligible) > 360:
        eligible = [
            eligible[i] for i in np.linspace(0, len(eligible) - 1, 360, dtype=int)
        ]
    a = np.stack([poses[f] for f in eligible])
    centers = a[:, :3, 3]
    axes = a[:, :3, 2]
    index = len(eligible) // 2
    chosen = []
    nearest = np.full(len(a), np.inf)
    for _ in range(min(count, len(a))):
        chosen.append(index)
        dist = (
            np.sum((centers - centers[index]) ** 2, axis=1) / 0.45**2
            + np.sum((axes - axes[index]) ** 2, axis=1) / 0.52**2
        )
        nearest = np.minimum(nearest, dist)
        nearest[chosen] = -1
        index = int(nearest.argmax())
        if nearest[index] < 0.15:
            break
    return sorted(eligible[i] for i in chosen)
