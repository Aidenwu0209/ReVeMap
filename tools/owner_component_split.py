"""Test whether observed disconnected components of one physical ID are separate objects."""

from collections import defaultdict

import numpy as np
from consensus_instance_review import PROTECTED, physical_components
from physical_owner_hypotheses import observe
from scipy.spatial import cKDTree


def component_codes(vertices, classes, measured_count=None, *, protect_devices=True):
    """Propose large disjoint components. No new ID is created at this step."""
    n = len(vertices) if measured_count is None else measured_count
    if not 0 < n <= len(vertices):
        raise ValueError("Invalid prefix")
    v = vertices[:n]
    words = v["semantic_id"]
    ids = v["instance_id"]
    xyz = np.column_stack([v[k] for k in "xyz"]).astype("f4")
    ignore = {
        "wall",
        "floor",
        "ceiling",
        "background",
        "unknown",
        "void",
        "unlabeled",
        "unlabelled",
    }
    if protect_devices:
        ignore |= PROTECTED | {"display"}
    ignored = [int(k) for k, name in classes.items() if name.strip().lower() in ignore]
    valid = (ids > 0) & ~np.isin(words, ignored)
    blocked = set(ids[v["grounded_name_id"] > 0])
    if protect_devices:
        devices = [
            int(k)
            for k, name in classes.items()
            if name.strip().lower() in PROTECTED | {"display"}
        ]
        blocked.update(ids[np.isin(words, devices)])
    code = np.zeros(n, "i4")
    labels = []
    info = []
    keys = words.astype("i8") * (int(max(ids)) + 1) + ids
    active = np.flatnonzero(valid)
    ix = active[np.argsort(keys[active], kind="stable")]
    for sel in np.split(ix, 1 + np.flatnonzero(np.diff(keys[ix]))):
        if len(sel) < 450:
            continue
        term, oid = int(words[sel[0]]), int(ids[sel[0]])
        if oid in blocked:
            continue
        components = physical_components(xyz, sel)
        if len(components) < 2:
            continue
        main = components[0]
        if len(main) < 230:
            continue
        tree = cKDTree(xyz[main])
        hinge = None
        for piece in components[1:]:
            if len(piece) < max(170, 0.08 * len(main)):
                break
            if np.linalg.norm(np.ptp(xyz[piece], axis=0)) < 0.18:
                continue
            distance = tree.query(xyz[piece], workers=1)[0]
            if np.median(distance) < 0.22:
                continue
            if hinge is None:
                labels.append((term, oid))
                hinge = len(labels)
                code[main] = hinge
            labels.append((term, oid))
            code[piece] = len(labels)

            def original(idx):
                src = v["native_source_instance_id"][idx]
                names, counts = np.unique(src[src > 0], return_counts=True)
                if not len(names) or max(counts) < 0.27 * len(idx):
                    return -1
                return int(names[np.argmax(counts)])

            a = original(main)
            b = original(piece)
            info.append(
                {
                    "word": term,
                    "source": oid,
                    "anchor": hinge,
                    "part": len(labels),
                    "major": len(main),
                    "minor": len(piece),
                    "gap": float(distance.min()),
                    "median": float(np.median(distance)),
                    "native_agree": (a > 0 and a == b),
                    "native_split": (min(a, b) > 0 and a != b),
                }
            )
    return np.array(labels, "i4").reshape(-1, 2), code, info


def split(vertices, labels, codes, info, records, mode="strict"):
    """Assign new IDs only when distinct masks support the same split over poses."""
    if mode not in ("strict", "balanced", "permissive"):
        raise ValueError(mode)
    ev = observe(labels, records, np.empty((0, 6), "i4"))
    owners = vertices["instance_id"].copy()
    nextid = int(max(owners))
    n = len(codes)
    if n > len(owners):
        raise ValueError("Capture exceeds measured vertices")
    xyz = np.column_stack([vertices[k] for k in "xyz"]).astype("f4")
    accepted = []
    groups = defaultdict(list)
    for r in info:
        groups[r["anchor"]].append(r)
    for anchor, parts in groups.items():
        # Keep multi-way ambiguities intact.
        if len(parts) > 1:
            continue
        r = parts[0]
        e = ev[anchor, r["part"]]
        same = len(e[1] | e[2])
        apart = len(e[-1] | e[-2])
        if same or r["native_agree"] or not apart:
            continue
        if mode == "strict" and (apart < 3 or not r["native_split"] or r["gap"] < 0.15):
            continue
        if mode == "balanced" and (
            apart < 2 or not (r["native_split"] or r["gap"] > 0.22)
        ):
            continue
        if mode == "permissive" and not (apart >= 2 or r["native_split"]):
            continue
        changed = np.flatnonzero(codes == r["part"])
        anchor_idx = np.flatnonzero(codes == anchor)
        valid = (vertices["instance_id"] == r["source"]) & (
            vertices["semantic_id"] == r["word"]
        )
        if not valid[changed].all() or not valid[anchor_idx].all():
            raise ValueError("Capture and live map disagree")
        nextid += 1
        if nextid > np.iinfo(owners.dtype).max:
            raise OverflowError("ID space exhausted")
        owners[changed] = nextid
        # Reassign only unambiguous suffix points attached to this surface.
        suffix = np.flatnonzero(valid[n:]) + n
        if len(suffix):
            d = cKDTree(xyz[changed]).query(xyz[suffix], workers=1)[0]
            main = cKDTree(xyz[anchor_idx]).query(xyz[suffix], workers=1)[0]
            owners[suffix[(d < 0.09) & (d + 0.025 < main)]] = nextid
        accepted.append(dict(r, groups=apart, target=nextid))
    return owners, accepted
