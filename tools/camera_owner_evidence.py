"""Associate measured panoptic masks across distinct registered camera positions."""

import numpy as np
from heavy_rgbd_camera import view_groups
from render_observed_camera import AlignedSensor
from view_consensus import visible


def camera_tracks(
    vertices,
    xyz,
    colors,
    inverse,
    reg,
    branches,
    sensor,
    records,
    root,
    lookup,
    check,
    mode,
):
    # Each representative is in its original trajectory's coordinate system.
    vxyz = np.column_stack([vertices[k] for k in ("x", "y", "z")])
    vrgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")]).astype("f4")
    deviation = np.linalg.norm(vxyz - xyz[inverse], axis=1) + 0.00028 * np.abs(
        vrgb - colors[inverse]
    ).mean(1)
    reps = []
    for lo, hi, poses in branches:
        sub = inverse[lo:hi]
        order = np.lexsort((deviation[lo:hi], sub))
        indices = lo + order[np.r_[True, sub[order][1:] != sub[order][:-1]]]
        reps.append((indices, poses))
    n = len(xyz)
    samples = []
    labels = []
    observation_weights = []
    eligible = sorted(records)
    groups = view_groups(branches, eligible)
    cam = AlignedSensor(sensor)
    used = []
    try:
        for group in groups:
            cell_best = np.zeros(n, "f4")
            cell_code = np.full(n, -1, "i8")
            for f in group:
                r = records[f]
                dep = cam.depth(f)
                rgb = cam.color(f).reshape(-1, 3)
                path = root / "frames" / f"{f:06}.npz"
                with np.load(check(path, r["mask_sha256"]), allow_pickle=False) as z:
                    seg = z["local_instance"]
                    term = z["semantic"]
                    cf = z["confidence"]
                if seg.shape != dep.shape:
                    continue
                rr = []
                pp = []
                for rep, poses in reps:
                    if f in poses:
                        j, px = visible(reg[rep], poses[f], cam, dep, rgb, vrgb[rep], 0)
                        rr.append(rep[j])
                        pp.append(px)
                if not rr:
                    continue
                true = np.concatenate(rr)
                pix = np.concatenate(pp)
                cell, first = np.unique(inverse[true], return_index=True)
                pix = pix[first]
                at = true[first]
                lids = seg.ravel()[pix]
                terms = term.ravel()[pix]
                scores = cf.ravel()[pix]
                for li in np.unique(lids[lids > 0]):
                    m = np.flatnonzero((lids == li) & (scores > 0.28))
                    if len(m) < 14:
                        continue
                    c = cell[m]
                    raw_ids = terms[m]
                    words = np.full(len(m), -1, dtype="i4")
                    known = (raw_ids >= 0) & (raw_ids < len(lookup))
                    words[known] = lookup[raw_ids[known]]
                    valid = words[words >= 0]
                    if not len(valid):
                        continue
                    w = int(np.bincount(valid).argmax())
                    plausible = words == w
                    c = c[plausible]
                    m = m[plausible]
                    if len(c) < 14:
                        continue
                    owners = vertices["instance_id"][at[m]]
                    # Only count identities whose established object word is consistent with this mask.
                    ids, ct = np.unique(
                        owners[(owners > 0) & (mode[np.maximum(owners, 0)] == w)],
                        return_counts=True,
                    )
                    if not len(ids):
                        continue
                    rank = np.argsort(-ct)
                    ids = ids[rank]
                    ct = ct[rank]
                    oid = int(ids[0])
                    if ct[0] < 7 or ct[0] < 0.12 * len(c):
                        continue
                    if ct[0] >= 0.55 * ct.sum():
                        quality = float(np.median(scores[m])) * (
                            0.6 + 0.4 * ct[0] / ct.sum()
                        )
                        ok = quality > cell_best[c]
                        ii = c[ok]
                        cell_best[ii] = quality
                        cell_code[ii] = w * (len(mode) + 1) + oid
                if len(cell) > 9:
                    used.append(f)
            c = np.flatnonzero(cell_code >= 0)
            samples.append(c)
            labels.append(cell_code[c])
            observation_weights.append(cell_best[c])
    finally:
        cam.close()
    if not samples or not sum(map(len, samples)):
        return {
            "cell": np.empty(0, "i4"),
            "word": np.empty(0, "i4"),
            "owner": np.empty(0, "i4"),
            "votes": np.empty(0, "i4"),
            "share": np.empty(0, "f4"),
        }, {
            "groups": len(groups),
            "frames": sorted(set(used)),
        }
    c = np.concatenate(samples)
    code = np.concatenate(labels)
    wt = np.concatenate(observation_weights)
    stride = int(code.max()) + 1
    flat, rev, ct = np.unique(
        c.astype("i8") * stride + code, return_inverse=True, return_counts=True
    )
    rev = rev.ravel()
    mass = np.bincount(rev, weights=wt)
    ix, val = np.divmod(flat, stride)
    order = np.lexsort((val, -mass, ix))
    win = order[np.r_[True, np.diff(ix[order]) != 0]]
    ids = ix[win]
    word, owner = np.divmod(val[win], len(mode) + 1)
    prob = mass[win] / np.maximum(1e-8, np.bincount(ix, weights=mass, minlength=n)[ids])
    return {
        "cell": ids.astype("i4"),
        "word": word.astype("i4"),
        "owner": owner.astype("i4"),
        "votes": ct[win].astype("u2"),
        "share": prob.astype("f4"),
    }, {
        "groups": len(groups),
        "frames": sorted(set(used)),
    }
