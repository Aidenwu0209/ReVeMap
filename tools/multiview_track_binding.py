"""Link duplicate 3D object fragments via measured RGB-D mask agreement.

Owners may change only within an existing open word. Device owners, named
geometry and structural background remain untouched. Independent camera
centres vote at most once per edge. The original point order is preserved.
"""

from collections import defaultdict
from contextlib import closing

import numpy as np
from consensus_instance_review import PROTECTED
from heavy_rgbd_camera import view_groups
from object_depth_fusion import normalized
from render_observed_camera import AlignedSensor
from scipy.spatial import cKDTree
from view_consensus import visible

SKIP = {
    normalized(x)
    for x in PROTECTED | {"wall", "floor", "unknown", "unlabeled", "ceiling"}
}
PROTECT = {normalized(x) for x in PROTECTED}


def locked(v, names):
    term = [int(k) for k, t in names.items() if normalized(t) in PROTECT]
    return np.unique(
        v["instance_id"][(v["grounded_name_id"] > 0) | np.isin(v["semantic_id"], term)]
    )


def nodes(v, names, n):
    labels = v["semantic_id"]
    owners = v["instance_id"]
    mask = (
        (owners > 0)
        & ~np.isin(owners, locked(v, names))
        & ~np.isin(labels, [int(k) for k, t in names.items() if normalized(t) in SKIP])
    )
    order = np.flatnonzero(mask)
    if not len(order):
        return []
    order = order[np.lexsort((owners[order], labels[order]))]
    cuts = (
        np.flatnonzero((np.diff(owners[order]) != 0) | (np.diff(labels[order]) != 0))
        + 1
    )
    result = []
    for j in np.split(order, cuts):
        old = j[j < n]
        if len(old) < 8:
            continue
        sampled = old[np.linspace(0, len(old) - 1, min(len(old), 1800), dtype=int)]
        xyz = np.column_stack([v[k][sampled] for k in "xyz"])
        result.append(
            {
                "word": int(labels[j[0]]),
                "owner": int(owners[j[0]]),
                "size": len(j),
                "j": sampled,
                "xyz": xyz,
                "bounds": np.quantile(xyz, [0.03, 0.97], axis=0),
                "tree": cKDTree(xyz),
            }
        )
    return sorted(result, key=lambda x: (x["size"], -x["owner"]))


def propose(objects, rgb):
    edges = []
    for i, a in enumerate(objects):
        for j in range(i + 1, len(objects)):
            b = objects[j]
            if a["word"] != b["word"] or b["size"] < 50:
                continue
            lo = np.maximum(a["bounds"][0], b["bounds"][0])
            hi = np.minimum(a["bounds"][1], b["bounds"][1])
            if np.linalg.norm(np.maximum(lo - hi, 0)) > 0.20:
                continue
            d, k = b["tree"].query(a["xyz"])
            if np.min(d) > 0.15:
                continue
            delta = np.abs(rgb[a["j"]].astype("f4") - rgb[b["j"][k]]).mean(1)
            contact = d < 0.10
            edges.append(
                {
                    "a": i,
                    "b": j,
                    "word": a["word"],
                    "source": a["owner"],
                    "target": b["owner"],
                    "size": a["size"],
                    "other": b["size"],
                    "near": float(np.mean(d < 0.065)),
                    "touch": int(np.sum(contact)),
                    "gap": float(d.min()),
                    "dist": float(np.median(d)),
                    "rgb": float(np.median(delta[contact])) if contact.any() else 256.0,
                    "same": 0,
                    "split": 0,
                    "shared": 0,
                    "covis": 0,
                }
            )
    return edges


def evidence_for_frame(slot, pixels, frame, term):
    # A ray may intersect several nearby points. Count it once per fragment.
    out = {}
    if not len(slot):
        return out
    ids = frame["instance"].ravel()[pixels]
    words = frame["semantic"].ravel()[pixels]
    good = (ids > 0) & (frame["confidence"].ravel()[pixels] >= 0.35)
    ix = np.flatnonzero(good)
    ix = ix[np.argsort(slot[ix])]
    for z in np.split(ix, np.flatnonzero(np.diff(slot[ix])) + 1):
        if len(z) < 5:
            continue
        r = int(slot[z[0]])
        z = z[np.unique(pixels[z], return_index=True)[1]]
        voted = z[words[z] == term[r]] if term[r] > 0 else z
        if len(voted) < max(5, 0.40 * len(z)):
            continue
        vals, cnt = np.unique(ids[voted], return_counts=True)
        m = cnt.argmax()
        if cnt[m] >= 0.63 * len(voted):
            out[r] = (int(vals[m]), int(cnt[m]), float(cnt[m] / len(voted)))
    return out


def count_group(edges, observations):
    for e in edges:
        pairs = [
            (r[e["a"]], r[e["b"]]) for r in observations if e["a"] in r and e["b"] in r
        ]
        if not pairs:
            continue
        e["covis"] += 1
        positives = [min(x[1], y[1]) for x, y in pairs if x[0] == y[0]]
        negatives = [
            min(x[1], y[1]) for x, y in pairs if x[0] != y[0] and min(x[2], y[2]) > 0.73
        ]
        if negatives and max(negatives) >= 8:
            e["split"] += 1
        elif positives:
            e["same"] += 1
            e["shared"] += max(positives)


def collect(v, names, positions, branches, sensor, cache, frames, native):
    n = len(positions)
    rgb = np.column_stack([v[k][:n] for k in ("red", "green", "blue")])
    obj = nodes(v, names, n)
    edges = propose(obj, rgb)
    if not edges:
        return []
    ids = sorted({e[k] for e in edges for k in ("a", "b")})
    terms = {normalized(t): int(k) for k, t in native.items()}
    labels = {int(k): normalized(t) for k, t in names.items()}
    term = {k: terms.get(labels[obj[k]["word"]], -1) for k in ids}
    all_j = np.concatenate([obj[k]["j"] for k in ids])
    slots = np.repeat(ids, [len(obj[k]["j"]) for k in ids])
    projections = []
    for lo, hi, poses in branches:
        z = (all_j >= lo) & (all_j < hi)
        if z.any():
            selected = all_j[z]
            projections.append((positions[selected], rgb[selected], slots[z], poses))
    with closing(AlignedSensor(sensor)) as cam:
        for group in view_groups(branches, frames):
            obs = []
            for f in group:
                frame = cache.read(f)
                owners = []
                pixels = []
                for xyz, color, local, poses in projections:
                    if f not in poses:
                        continue
                    j, p = visible(
                        xyz,
                        poses[f],
                        cam,
                        frame["depth"],
                        frame["color"].reshape(-1, 3),
                        color,
                        0,
                    )
                    owners.append(local[j])
                    pixels.append(p)
                if owners:
                    obs.append(
                        evidence_for_frame(
                            np.concatenate(owners), np.concatenate(pixels), frame, term
                        )
                    )
            count_group(edges, obs)
    return edges


def allows(e, policy):
    votes = e["same"]
    if e["split"] or votes < 1:
        return False
    if policy == "strict":
        return votes >= 3 and e["shared"] >= 36 and e["near"] > 0.12 and e["rgb"] <= 35
    if policy == "matched":
        return (
            votes >= 2
            and e["touch"] >= 8
            and e["rgb"] <= 50
            and (e["near"] >= 0.05 or e["gap"] < 0.045)
        ) or (votes >= 1 and e["near"] > 0.5 and e["rgb"] <= 25 and e["shared"] >= 16)
    if policy == "linked":
        return (votes >= 2 and e["gap"] < 0.12) or (
            votes >= 1 and e["near"] > 0.07 and e["rgb"] <= 44
        )
    raise ValueError(policy)


def assign(edges, policy):
    possible = defaultdict(list)
    for e in edges:
        if allows(e, policy):
            weight = e["same"] * (1 + e["near"]) / (1 + e["gap"] * 10)
            possible[e["a"]].append((weight, e))
    chosen = []
    for options in possible.values():
        options.sort(key=lambda x: -x[0])
        if len(options) == 1 or options[0][0] > options[1][0] * 1.25:
            chosen.append(options[0])
    links = []
    taken = set()
    for _, e in sorted(chosen, key=lambda x: -x[0]):
        if e["a"] in taken or e["b"] in taken:
            continue
        links.append(e)
        taken.update([e["a"], e["b"]])
    return links


def apply_links(v, names, links):
    owners = v["instance_id"]
    new = owners.copy()
    protected = set(locked(v, names))
    for e in links:
        if e["source"] in protected or e["target"] in protected:
            raise ValueError("locked object")
        keep = v["semantic_id"] == e["word"]
        take = keep & (owners == e["source"])
        if int(take.sum()) != e["size"] or not np.any(keep & (owners == e["target"])):
            raise ValueError("stale owner evidence")
        new[take] = e["target"]
    return new
