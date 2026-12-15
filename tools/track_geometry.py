"""Veto lookalike objects using physical surface agreement and pose stability."""

import numpy as np
from multiview_track_binding import assign
from object_depth_fusion import normalized


def _surface(cloud):
    _, axes = np.linalg.eigh(np.cov(cloud.T))
    local = cloud @ axes
    lo, hi = np.quantile(local, [0.05, 0.95], axis=0)
    return axes[:, 0], hi - lo


def shape_pair(a, b):
    na, da = _surface(a)
    nb, db = _surface(b)
    # A nearby parallel face can have the same 2D mask but be a different object.
    if da[0] < db[0]:
        normal, extent = na, da
    else:
        normal, extent = nb, db
    separation = abs(np.median(a @ normal) - np.median(b @ normal))
    return {
        "parallel": float(abs(na @ nb)),
        "thickness": float(extent[0]),
        "transverse": float(extent[1]),
        "offset": float(separation),
        "radius": float(max(da[-1], db[-1])),
    }


def veto(e, shape, has_native, *, relative=False):
    flat = shape["thickness"] < 0.06 and shape["transverse"] > 3 * shape["thickness"]
    if relative:
        # Thickness grows with registration uncertainty. Use aspect ratio
        # instead of a fixed thickness cap for long, noisy surfaces.
        flat = flat or shape["transverse"] > 5 * shape["thickness"]
    if (
        flat
        and shape["parallel"] > 0.90
        and shape["offset"] > max(0.04, shape["thickness"])
    ):
        return "parallel_offset"
    if e["near"] < 0.05 and e["dist"] > 0.30 * shape["radius"]:
        return "thin_contact"
    if not has_native and (e["near"] < 0.35 or e["same"] < 3):
        return "insufficient_open_support"
    return None


def review(v, names, native, edges, alternates, policy):
    labels = {int(k): normalized(t) for k, t in names.items()}
    native = {normalized(t) for t in native.values()}

    def key(e):
        return (e["word"], e["source"], e["target"])

    alternate = {key(e): e for e in assign(alternates, "matched")}
    original = {key(e): e for e in assign(edges, "matched")}
    if policy == "dual" or policy == "surface":
        chosen = original
    elif policy in {"corrected", "relative"}:
        chosen = alternate
    else:
        raise ValueError(policy)
    result = []
    declined = []
    for k, e in chosen.items():

        def cloud(field, e=e):
            idx = np.flatnonzero(
                (v["semantic_id"] == e["word"]) & (v["instance_id"] == e[field])
            )
            if len(idx) > 6000:
                idx = idx[np.linspace(0, len(idx) - 1, 6000, dtype=int)]
            return np.column_stack([v[x][idx] for x in "xyz"])

        shape = shape_pair(cloud("source"), cloud("target"))
        paired = k in alternate and k in original
        reason = veto(
            e, shape, labels[e["word"]] in native, relative=policy == "relative"
        )
        if policy == "dual" and not paired:
            reason = "pose_disagreement"
        row = dict(**e, shape=shape, paired=paired)
        if reason:
            declined.append(dict(**row, reason=reason))
        else:
            result.append(row)
    return result, declined
