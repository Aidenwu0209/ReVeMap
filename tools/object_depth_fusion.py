"""Local object surfaces from registered RGB-D measurements and distributed camera votes."""

import numpy as np
from scipy.spatial import cKDTree


def normalized(word):
    s = "".join(str(word).casefold().split())
    return {"refridgerator": "refrigerator"}.get(s, s)


def sample_view(frame, pose, k, lookup, valid, stride=4):
    """Backproject locally continuous depths inside a measured object mask."""
    depth = frame["depth"]
    y, x = np.mgrid[3 : depth.shape[0] - 3 : stride, 3 : depth.shape[1] - 3 : stride]
    y, x = y.ravel(), x.ravel()
    z = depth[y, x].astype("f4") * 0.001
    raw = frame["semantic"]
    inst = frame["instance"]
    name = lookup[raw[y, x]]
    score = frame["confidence"][y, x]
    ok = (
        (name > 0)
        & (z > 0.28)
        & (z < 5)
        & valid[y, x]
        & (score >= 0.35)
        & (inst[y, x] > 0)
    )
    for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        ok &= (inst[y + dy, x + dx] == inst[y, x]) & (raw[y + dy, x + dx] == raw[y, x])
        ok &= np.abs(depth[y + dy, x + dx] * 0.001 - z) < 0.025 + 0.006 * z
    y, x, z = y[ok], x[ok], z[ok]
    pos = np.column_stack(((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z))
    xyz = pos @ pose[:3, :3].T + pose[:3, 3]
    return xyz.astype("f4"), frame["color"][y, x], name[ok], score[ok], inst[y, x]


def fuse_sample_groups(samples, pitch=0.024):
    """One ballot per spatial camera group and cell. Reject semantic and color disagreements."""
    if not samples:
        return None
    p, c, w, score, instance, group, view, alternate = [
        np.concatenate(a) for a in zip(*samples)
    ]
    if not len(p):
        return None
    key = np.floor(p / pitch).astype("i8")
    if np.any(np.abs(key) >= 2**19):
        raise ValueError("position out of bounds")
    voxel = (key[:, 0] << 40) + (key[:, 1] << 20) + key[:, 2]
    rank = np.lexsort((-score, group, voxel))
    ix = rank[np.r_[True, (np.diff(voxel[rank]) != 0) | (np.diff(group[rank]) != 0)]]
    start = np.flatnonzero(np.r_[True, np.diff(voxel[ix]) != 0])
    count = np.diff(np.r_[start, len(ix)])
    good = (count >= 2) & (
        np.maximum.reduceat(w[ix], start) == np.minimum.reduceat(w[ix], start)
    )
    agree = np.max(
        np.maximum.reduceat(c[ix], start, axis=0)
        - np.minimum.reduceat(c[ix], start, axis=0),
        axis=1,
    )
    good &= agree <= 59
    if not good.any():
        return None

    def mean(a):
        return (
            np.add.reduceat(a[ix].astype("f8"), start, axis=0)[good]
            / count[good].reshape((-1,) + (1,) * (a.ndim - 1))
        ).astype("f4")

    sel = np.repeat(good, count)
    other = mean(alternate)
    offset = alternate[ix[sel]] - np.repeat(other, count[good], axis=0)
    spread = np.maximum.reduceat(
        np.linalg.norm(offset, axis=1), np.cumsum(np.r_[0, count[good][:-1]])
    )
    return {
        "alternate": other,
        "spread": spread,
        "registered": mean(p),
        "rgb": np.rint(mean(c)).astype("u1"),
        "word": w[ix[start[good]]],
        "views": count[good].astype("i4"),
        "confidence": mean(score),
        "variation": agree[good],
        "region": ((view[ix[sel]].astype("i8") << 32) + instance[ix[sel]].astype("i8")),
    }


def reconstruct(
    frames, vertices, registered, cut, classes, native_classes, k, valid, stride=4
):
    """Fit a local deformation independently in each neighborhood in original map order."""
    if not 0 < cut <= len(vertices) or len(registered) < cut:
        raise ValueError("Invalid primary trajectory span")
    names = {normalized(name): int(key) for key, name in classes.items()}
    present = set(np.unique(vertices["semantic_id"]))
    lookup = np.zeros(max(map(int, native_classes)) + 1, "i4")
    for key, name in native_classes.items():
        word = normalized(name)
        if (
            word
            not in {
                "unknown",
                "void",
                "none",
                "unlabeled",
                "background",
                "wall",
                "floor",
                "ceiling",
            }
            and names.get(word) in present
        ):
            lookup[int(key)] = names[word]
    samples = []
    for group, frame_id, frame, pose, other in frames:
        a = sample_view(frame, np.asarray(pose), k, lookup, valid, stride)
        if len(a[0]):
            alt = (
                (a[0] - pose[:3, 3]) @ pose[:3, :3] @ other[:3, :3].T + other[:3, 3]
                if other is not None
                else np.full_like(a[0], np.nan)
            )
            samples.append(
                (
                    *a,
                    np.full(len(a[0]), group, "i4"),
                    np.full(len(a[0]), frame_id, "i4"),
                    alt.astype("f4"),
                )
            )
    cloud = fuse_sample_groups(samples)
    if cloud is None:
        return {}
    del samples
    p = cloud["registered"]
    target = np.column_stack([vertices[key] for key in "xyz"])
    base = registered[:cut]
    tree = cKDTree(base)
    d, nb = tree.query(p, k=6, distance_upper_bound=0.155)
    ok = d[:, -1] < 0.155
    if not ok.any():
        return {}

    def subset(a, mask):
        return {
            key: x[np.repeat(mask, a["views"])] if key == "region" else x[mask]
            for key, x in a.items()
        }

    cloud = subset(cloud, ok)
    p = p[ok]
    d = d[ok]
    nb = nb[ok]
    delta = target[nb] - base[nb]
    weights = 1 / np.maximum(0.009, d) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    shift = (delta * weights[:, :, None]).sum(axis=1)
    scatter = np.sqrt(
        (weights * np.square(delta - shift[:, None]).sum(axis=2)).sum(axis=1)
    )
    cloud["xyz"] = (p + shift).astype("f4")
    cloud["disagreement"] = np.linalg.norm(
        cloud.pop("alternate") - cloud["xyz"], axis=1
    )
    cloud["scatter"] = scatter.astype("f4")
    cloud["distance"] = d[:, 0].astype("f4")
    ok = (scatter <= 0.016) & (d[:, 0] < 0.105)
    if not ok.any():
        return {}
    cloud = subset(cloud, ok)
    tree = cKDTree(target)
    dd, j = tree.query(cloud["xyz"], k=9)
    w = vertices["semantic_id"][j]
    owner = vertices["instance_id"][j]
    color = np.column_stack([vertices[key] for key in ["red", "green", "blue"]])
    diff = np.abs(color[j].astype("i2") - cloud["rgb"][:, None, :]).mean(axis=2)
    label = cloud["word"]
    hit = (w == label[:, None]) & (owner > 0) & (diff <= 36) & (dd <= 0.115)
    primary = owner[np.arange(len(j)), np.argmax(hit, axis=1)]
    # Estimate physical identity for each individual mask using all of its matched surface cells.
    region, inv = np.unique(cloud.pop("region"), return_inverse=True)
    inv = inv.ravel()
    cell = np.repeat(np.arange(len(label)), cloud["views"])
    anchor = (
        (hit.sum(axis=1) >= 5)
        & (dd[:, 0] < 0.026)
        & np.all(~hit | (owner == primary[:, None]), axis=1)
    )
    src = anchor[cell]
    pairs = np.column_stack([inv[src], primary[cell[src]]])
    if len(pairs) == 0:
        return {}
    pairs, num = np.unique(pairs, axis=0, return_counts=True)
    best = np.zeros(len(region), "i4")
    denom = np.bincount(inv[src], minlength=len(region))
    ok = (num >= 9) & (num >= 0.78 * denom[pairs[:, 0]])
    best[pairs[ok, 0]] = pairs[ok, 1]
    ids = best[inv]
    off = np.cumsum(np.r_[0, cloud["views"][:-1]])
    winner = np.maximum.reduceat(ids, off)
    support = np.add.reduceat((ids > 0).astype("i4"), off)
    rival = np.maximum.reduceat((ids > 0) & (ids != winner[cell]), off)
    support[rival] = 0
    cloud.update(
        owner=winner,
        ballots=support,
        rival=rival,
        anchor=j[:, 0].astype("i4"),
        gap=dd[:, 0].astype("f4"),
        close=dd[:, -1].astype("f4"),
        color=diff[:, 0].astype("f4"),
        same=((w == label[:, None]) & (owner == winner[:, None])).sum(1).astype("i4"),
        competing=((owner > 0) & (owner != winner[:, None])).sum(1).astype("i4"),
    )
    local = target[j]
    offsets = local - local.mean(1, keepdims=True)
    ev, vec = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
    cloud["flat"] = (ev[:, 1] > 0.00004) & (ev[:, 0] < 0.20 * ev[:, 1])
    cloud["normal_error"] = np.abs(
        ((cloud["xyz"] - local.mean(1)) * vec[:, :, 0]).sum(1)
    ).astype("f4")
    return cloud
