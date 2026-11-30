"""Attach witnessed object names to the final map using native RGB-D evidence.

The overlay is indexed in final vertex order. Its object IDs refer to the
archived native evidence records. Panoptic IDs keep their separate namespace.
"""
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from observed_color_guard import Sensor, coordinates, crop_votes, rgb
from retain_witnessed_doors import estimated_poses


def normalized(text):
    name = " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))
    return {"tool box": "toolbox", "computer monitor": "monitor",
            "cardboard box": "box", "refridgerator": "refrigerator",
            "shower curtain": "showercurtain"}.get(name, name)


def candidate(record, native_class):
    name = normalized(record["vlm_name"])
    parent = normalized(native_class)
    if name in {"", "unknown", "unlabeled", "otherfurniture"}:
        return None
    # A conflicting head noun (e.g. bicycle from a curtain crop) is metadata only.
    if name != parent and not name.endswith(" " + parent):
        return None
    frames = defaultdict(list)
    for e in record["evidence"]:
        if (e.get("valid") and e.get("executed")
                and e["candidate_instance_id"] == record["instance_id"]
                and e["sam_class_id"] == record["semantic_id"]
                and e["projected_instance_share"] >= 0.72 and e["visible_points"] >= 60):
            frames[int(e["frame_id"])].append(e)
    yes = [f for f, rows in frames.items()
           if {normalized(r["label"]) for r in rows} == {name}]
    if len(yes) < 3 or max(yes) - min(yes) < 10 or len(yes) < 0.70 * len(frames):
        return None
    # Sample supporters and dissenters separately; a frame casts at most one vote.
    def sample(ids, limit):
        ordered = sorted(ids)
        return [ordered[j] for j in np.unique(
            np.linspace(0, len(ordered) - 1, min(limit, len(ordered))).round().astype(int))]
    use = sample(yes, 12) + sample(set(frames) - set(yes), 6)
    return name, {i: frames[i] for i in use}


def predict(native_vertices, final_vertices, native_classes, classes, records, sensor, trajectory):
    label_names = {int(i): v for i, v in classes.items()}
    codes = {normalized(v): int(i) for i, v in classes.items()}
    protected = {codes[k] for k in ("door", "curtain", "showercurtain") if k in codes}
    generic = {codes[k] for k in ("unknown", "unlabeled", "otherfurniture") if k in codes}
    active = {}
    receipts = []
    for rec in records:
        oid = int(rec["instance_id"])
        parent = native_classes[str(rec["semantic_id"])]
        info = dict(object_id=oid, native_class=parent, native_name=rec["vlm_name"],
                    status="archived_only", displayed_vertices=0)
        receipts.append(info)
        proposal = candidate(rec, parent)
        if proposal is None or proposal[0] in codes:
            continue
        label, frames = proposal
        if label not in {v for v in label_names.values()}:
            label_names[max(label_names) + 1] = label
        code = next(i for i, value in label_names.items() if value == label)
        active[oid] = (rec, info, code, label, frames)
        info.update(status="no_confirmed_surface", display_name=label, frames=sorted(frames))
    chunks = []
    if active:
        xyz = coordinates(native_vertices)
        native_rgb = rgb(native_vertices).astype("i2")
        target = coordinates(final_vertices)
        target_rgb = rgb(final_vertices).astype("i2")
        owners = native_vertices["instance_id"]
        types = native_vertices["semantic_id"]
        tree = cKDTree(xyz)
        groups = defaultdict(list)
        for start in range(0, len(target), 125000):
            end = min(start + 125000, len(target))
            dist, pair = tree.query(target[start:end], k=2, distance_upper_bound=0.05)
            ix = np.flatnonzero(np.isfinite(dist[:, 1]))
            left, right = pair[ix].T
            oid = owners[left]
            use = (np.isin(oid, list(active)) & (oid == owners[right])
                   & (types[left] == types[right])
                   & (np.abs(native_rgb[left] - target_rgb[start + ix]).max(axis=1) <= 24))
            for k in np.unique(oid[use]):
                match = use & (oid == k) & (types[left] == active[k][0]["semantic_id"])
                groups[k].append(start + ix[match])
        poses, _ = estimated_poses(trajectory)
        camera = Sensor(sensor)
        try:
            for oid, parts in groups.items():
                rec, info, code, label, frames = active[oid]
                ix = np.concatenate(parts)
                parent = normalized(info["native_class"])
                current = final_vertices["semantic_id"][ix]
                parent_code = codes.get(parent, -1)
                # Specific native subtypes can refine their own parent or a generic.
                # An out-of-taxonomy object may cross a concrete class only with
                # stronger depth support, and never replaces a door or curtain.
                allow = (~np.isin(current, list(protected)) | (current == parent_code))
                broad = np.isin(current, list(generic)) | (current == parent_code)
                strict = allow & ~broad & (parent_code == -1)
                kept = []
                for mask, votes, span in ((allow & broad, 2, 5), (strict, 3, 10)):
                    j = ix[mask]
                    if j.size:
                        visible = crop_votes(target[j], frames, label, camera, poses,
                                             normalized, votes, span)
                        kept.append(j[visible])
                if kept:
                    indices = np.concatenate(kept)
                    if len(indices):
                        info.update(status="displayed", displayed_vertices=len(indices))
                        chunks.append((indices, oid, code))
        finally:
            camera.close()
    if chunks:
        index = np.concatenate([r[0] for r in chunks]).astype("i4")
        obj = np.concatenate([np.full(len(i), o, "i4") for i, o, _ in chunks])
        labels = np.concatenate([np.full(len(i), k, "i4") for i, _, k in chunks])
        order = np.argsort(index)
        index, obj, labels = index[order], obj[order], labels[order]
        if np.any(np.diff(index) <= 0):
            raise ValueError("Ambiguous target ownership")
    else:
        index, obj, labels = (np.empty(0, "i4") for _ in range(3))
    return dict(index=index, object_id=obj, label_id=labels), label_names, receipts


def write_result(dest, native, base, classes, overlay, labels, objects, materialize=True):
    dest = Path(dest)
    np.savez_compressed(dest / "natural_overlay.npz", **overlay)
    (dest / "natural_classes.json").write_text(json.dumps(labels, indent=2))
    (dest / "natural_objects.json").write_text(json.dumps(objects, indent=2))
    shutil.copyfile(native / "names.json", dest / "native_names.json")
    if not materialize:
        return
    fields = [("display_semantic_id", "<i4"), ("native_object_id", "<i4")]
    vertices = np.empty(len(base), dtype=base.dtype.descr + fields)
    for name in base.dtype.names:
        vertices[name] = base[name]
    vertices["display_semantic_id"] = base["semantic_id"]
    vertices["native_object_id"] = 0
    ix = overlay["index"]
    vertices["display_semantic_id"][ix] = overlay["label_id"]
    vertices["native_object_id"][ix] = overlay["object_id"]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(dest / "map_natural_labeled.ply")
