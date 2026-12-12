"""Use RGB-D evidence for per-object gaps, with explicit abstention at rival boundaries."""

import numpy as np
from object_depth_fusion import normalized
from scipy.spatial import cKDTree


def accepted(a, mode):
    matched = (
        (a["owner"] > 0)
        & (a["ballots"] >= 2)
        & (a["confidence"] >= 0.55)
        & (a["scatter"] < 0.010)
        & (a["color"] <= 25)
    )
    close = (a["close"] < 0.09) & (a["gap"] < 0.065)
    clean = (a["same"] >= 7) & (a["competing"] == 0)
    plane = a["flat"] & (a["normal_error"] < 0.014)
    strong = (a["ballots"] >= 3) & (a["confidence"] >= 0.7)
    if mode in ("stable", "extended", "sparse"):
        stable = (a["disagreement"] < 0.10) & (a["spread"] < 0.043)
        weak = (a["disagreement"] < 0.16) & (a["spread"] < 0.032)
        enough = (a["same"] >= 5) & (a["competing"] == 0)
        if mode == "sparse":
            return (
                matched
                & stable
                & close
                & enough
                & (plane | strong)
                & (a["gap"] > 0.013)
            )
        if mode == "extended":
            return (
                matched
                & close
                & enough
                & (plane | strong)
                & (a["gap"] > 0.010)
                & (stable | (weak & strong))
            )
        return (
            matched
            & close
            & stable
            & (a["same"] >= 4)
            & (a["competing"] <= 1)
            & (plane | strong)
            & (a["gap"] > 0.011)
        )
    if mode in ("verified", "dual", "local", "shell"):
        loose = (
            (a["ballots"] >= 2)
            & (a["confidence"] >= 0.55)
            & (a["scatter"] < 0.012)
            & (a["color"] <= 28)
        )
        alt = (a["disagreement"] <= 0.115) & (a["spread"] < 0.05)
        if mode == "verified":
            alt = (a["disagreement"] <= 0.065) & (a["spread"] < 0.032)
        if mode == "local":
            alt = (a["disagreement"] <= 0.18) & (a["spread"] < 0.07)
        clean = (a["same"] >= 5) & (a["competing"] == 0)
        if mode == "shell":
            return loose & close & clean & alt & (a["gap"] > 0.012) & (plane | strong)
        return (
            loose
            & close
            & clean
            & alt
            & (a["gap"] > 0.011)
            & (a["normal_error"] < 0.026)
        )
    if mode == "strict":
        return matched & close & clean & plane & (a["gap"] > 0.018)
    if mode == "wide":
        return (
            matched
            & close
            & (a["same"] >= 4)
            & (a["competing"] <= 1)
            & (plane | strong)
            & (a["gap"] > 0.011)
        )
    if mode == "coherent":
        return matched & close & clean & (plane | strong) & (a["gap"] > 0.014)
    if mode == "off":
        return np.zeros(len(a["xyz"]), bool)
    raise ValueError(mode)


def assignments(v, classes, a, mode):
    if mode == "off":
        return np.array([], dtype="i4"), np.array([], dtype="i4")
    good = (
        (a["ballots"] >= 2)
        & (a["confidence"] >= 0.62)
        & (a["scatter"] < 0.009)
        & (a["owner"] > 0)
        & (a["color"] <= 26)
    )
    if mode in ("interior", "unanimous"):
        good &= (a["disagreement"] < 0.14) & (a["spread"] < 0.045)
    if mode == "strict":
        good &= (a["ballots"] >= 3) & (a["confidence"] >= 0.71) & (a["competing"] == 0)
    if mode in ("dual", "dualwide", "inside", "guard"):
        good &= (a["disagreement"] < 0.115) & (a["spread"] < 0.05)
    if not good.any():
        return np.array([], dtype="i4"), np.array([], dtype="i4")
    p = a["xyz"]
    oid = a["owner"]
    w = a["word"]
    target = np.column_stack([v[k] for k in "xyz"])
    colors = np.column_stack([v[k] for k in ["red", "green", "blue"]])
    key = v["semantic_id"]
    owners = v["instance_id"]
    free = (owners <= 0) & (v["grounded_name_id"] <= 0)
    field = np.array(
        [
            int(k)
            for k, x in classes.items()
            if normalized(x) in {"floor", "wall", "ceiling", "unlabeled", "unknown"}
        ]
    )
    background = np.isin(key, field)
    mask = free & np.isin(key, np.r_[w[good], field])
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return idx, idx
    pool = np.flatnonzero(good)
    dist, ix = cKDTree(p[pool]).query(target[idx], distance_upper_bound=0.029)
    ok = ix < len(pool)
    j = idx[ok]
    src = pool[ix[ok]]
    dist = dist[ok]
    pixel = np.abs(colors[j].astype("i2") - a["rgb"][src]).mean(1)
    allow = (key[j] == w[src]) | background[j]
    allow &= (dist < 0.022) & (pixel <= 22)
    j, src, dist = j[allow], src[allow], dist[allow]
    if not len(j):
        return j, src
    # Nearby reconstructed cells, including contrary evidence, must agree on one physical object.
    local, t = cKDTree(p).query(target[j], k=6, distance_upper_bound=0.065)
    t = np.minimum(t, len(p) - 1)
    same = (
        (oid[t] == oid[src, None])
        & (w[t] == w[src, None])
        & (a["ballots"][t] >= 2)
        & np.isfinite(local)
    ).sum(axis=1)
    rival = ((oid[t] != oid[src, None]) & (a["ballots"][t] > 0) & (local < 0.04)).any(
        axis=1
    )
    base = (same >= 4) & ~rival & (a["competing"][src] == 0) & (a["same"][src] >= 2)
    if mode in ("dual", "dualwide", "inside", "guard"):
        base = (same >= 3) & ~rival & (a["competing"][src] <= 1)
        if mode == "inside":
            base &= (a["same"][src] >= 3) & (a["ballots"][src] >= 3)
        if mode == "dual":
            base &= (a["same"][src] >= 1) & (dist < 0.018)
        if mode == "guard":
            base &= (
                (a["same"][src] >= 1) & (a["ballots"][src] >= 3) & (pixel[allow] < 16)
            )
    elif mode in ("interior", "unanimous"):
        # A mask crossing an established edge should not move the edge. Require a coherent interior.
        inside = (a["same"][src] <= 1) & (same >= 5) & (a["confidence"][src] >= 0.75)
        base = (
            (same >= 4)
            & ~rival
            & (a["competing"][src] == 0)
            & (inside | (~background[j]))
        )
        if mode == "unanimous":
            base &= (a["ballots"][src] >= 3) & (same == 6)
    elif mode == "strict":
        base &= (same >= 5) & (dist < 0.016) & (a["same"][src] >= 3)
    elif mode == "wide":
        base = (same >= 3) & ~rival & (a["competing"][src] <= 1)
    elif mode not in ("coherent", "identity"):
        raise ValueError(mode)
    if mode == "identity":
        base &= ~background[j]
    return j[base], src[base]


def patch(v, classes, cloud, *, geometry="coherent", labels="coherent"):
    if not cloud:
        return {
            "index": np.empty(0, "i4"),
            "semantic_id": np.empty(0, "i4"),
            "instance_id": np.empty(0, "i4"),
            "append": np.empty(0, v.dtype),
            "registered": np.empty((0, 3), "f4"),
        }
    j, k = assignments(
        v, classes, cloud, "interior" if labels == "preserve_floor" else labels
    )
    if labels == "preserve_floor":
        # Through glass and open furniture, a foreground RGB mask can lie on measured floor depth.
        floor = [
            int(code) for code, name in classes.items() if normalized(name) == "floor"
        ]
        keep = ~np.isin(v["semantic_id"][j], floor)
        j, k = j[keep], k[keep]
    take = accepted(cloud, geometry)
    out = np.zeros(int(take.sum()), dtype=v.dtype)
    for col, name in enumerate("xyz"):
        out[name] = cloud["xyz"][take, col]
    for col, name in enumerate(("red", "green", "blue")):
        out[name] = cloud["rgb"][take, col]
    for key in (
        "benchmark_semantic_id",
        "benchmark_instance_id",
        "native_source_instance_id",
        "native_source_semantic_id",
    ):
        if key in out.dtype.names:
            out[key] = -1
    out["semantic_id"] = out["display_semantic_id"] = cloud["word"][take]
    out["instance_id"] = cloud["owner"][take]
    out["confidence"] = cloud["confidence"][take]
    return {
        "index": j.astype("i4"),
        "semantic_id": cloud["word"][k],
        "instance_id": cloud["owner"][k],
        "append": out,
        "registered": cloud["registered"][take],
    }
