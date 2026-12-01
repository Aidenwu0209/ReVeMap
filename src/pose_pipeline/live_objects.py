"""Read-only semantic object inspection and full-resolution PLY export."""
from collections import OrderedDict
import hashlib
import io
from pathlib import Path
import threading

import numpy as np
from plyfile import PlyData, PlyElement

from .live_io import read_json

_CACHE = OrderedDict()
_LOCK = threading.RLock()


def _path(root, value):
    if not value:
        raise FileNotFoundError("No completed point cloud")
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Object artifact escaped its session")
    return resolved


def _stamp(path):
    if path is None:
        return None
    try:
        s = path.stat()
        return str(path), s.st_mtime_ns, s.st_size
    except FileNotFoundError:
        return str(path), 0, 0


def native_files(root):
    from .device_gui import completed_result, pipeline_path
    result = completed_result(root)
    final = _path(root, result.get("final_cloud"))
    return (final, _path(root, result.get("raw_map") or final), _path(root, result.get("classes")),
            _path(root, result.get("names") or pipeline_path(root) / "fused/instance_names.json"),
            pipeline_path(root) / "GUI_RESULT.json")


def preview_budget(query):
    if "max_points" not in query:
        return None
    value = int(query["max_points"][0])
    if not 1 <= value <= 1_000_000:
        raise ValueError("Invalid point preview size")
    return value


def _groups(labels):
    order = np.argsort(labels, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(labels)]
    return (order[a:b] for a, b in zip(starts, starts[1:]) if b > a)


def _build(files, limit, key):
    final, raw, classes, names, _ = files
    vertices = PlyData.read(str(final))["vertex"].data
    if not {"x", "y", "z", "semantic_id", "instance_id"}.issubset(vertices.dtype.names):
        raise ValueError("This cloud has no per-point semantic / instance labels")
    xyz_all = np.column_stack([vertices[f] for f in "xyz"])
    finite = np.isfinite(xyz_all).all(axis=1)
    xyz = xyz_all if finite.all() else xyz_all[finite]
    indices = None if finite.all() else np.flatnonzero(finite)
    sem = vertices["semantic_id"] if indices is None else vertices["semantic_id"][indices]
    inst = vertices["instance_id"] if indices is None else vertices["instance_id"][indices]
    for labels in (sem, inst):
        if len(labels) and (labels.max() > 2**24 or labels.min() < -2**24):
            raise ValueError("Label IDs exceed viewer format precision")

    class_names = read_json(classes)
    name_rows = read_json(names) if names else []
    name_map = {int(n["instance_id"]): n.get("vlm_name") for n in name_rows if "instance_id" in n} if isinstance(name_rows, list) else {}
    groups, representatives = {}, []
    sample = limit is not None and len(xyz) > limit
    label_arrays = [("class", sem, "classes"), ("instance", inst, "instances")]
    terms = {int(row["id"]): row["term"] for row in name_rows if "term" in row and "id" in row} if isinstance(name_rows, list) else {}
    grounded = None
    if terms and "grounded_name_id" in vertices.dtype.names:
        grounded = vertices["grounded_name_id"] if indices is None else vertices["grounded_name_id"][indices]
        label_arrays.append(("term", grounded, "terms"))
    for kind, labels, field in label_arrays:
        rows = []
        for ids in _groups(labels):
            label = int(labels[ids[0]])
            if label <= 0:
                continue
            if sample:
                representatives.append(ids[len(ids) // 2])
            semantic_id = label
            if kind != "class":
                values, counts = np.unique(sem[ids], return_counts=True)
                semantic_id = int(values[np.argmax(counts)])
            if kind == "instance" and grounded is not None:
                codes, weights = np.unique(grounded[ids], return_counts=True)
                top = np.argmax(weights)
                if weights[top] * 2 > len(ids) and int(codes[top]) in terms:
                    name_map[label] = terms[int(codes[top])]
            rows.append({"kind": kind, "label_id": label, "semantic_id": semantic_id,
                         "semantic_name": terms[label] if kind == "term" else str(class_names.get(str(semantic_id), "unknown")),
                         "vlm_name": name_map.get(label) if kind == "instance" else None,
                         "point_count": len(ids), "size_m": np.ptp(xyz[ids], axis=0).tolist()})
        groups[field] = sorted(rows, key=lambda row: (-row["point_count"], row["label_id"]))

    take = slice(None)
    if sample:
        fixed = np.unique(representatives).astype(np.intp)
        if len(fixed) >= limit:
            take = fixed[np.linspace(0, len(fixed)-1, limit, dtype=np.intp)]
        else:
            remaining = np.ones(len(xyz), dtype=bool)
            remaining[fixed] = False
            pool = np.flatnonzero(remaining)
            uniform = pool[np.linspace(0, len(pool)-1, limit-len(fixed), dtype=np.intp)]
            take = np.sort(np.r_[fixed, uniform])
    original = take if indices is None else indices[take]
    rgb_source = vertices if final == raw else None
    if rgb_source is None:
        try:
            v = PlyData.read(str(raw))["vertex"].data
            if len(v) == len(vertices) and all(np.allclose(v[f][finite], vertices[f][finite], rtol=0, atol=1e-5) for f in "xyz"):
                rgb_source = v
        except (OSError, KeyError, ValueError):
            pass
    rgb_available = rgb_source is not None and {"red", "green", "blue"}.issubset(rgb_source.dtype.names)
    data = np.empty((len(xyz[take]), 8), dtype="<f4")
    data[:, :3] = xyz[take]
    data[:, 3:6] = .5
    if rgb_available:
        for j, channel in enumerate(("red", "green", "blue"), 3):
            data[:, j] = rgb_source[channel][original]
        data[:, 3:6] /= 255
    data[:, 6], data[:, 7] = sem[take], inst[take]
    catalog = {"revision": hashlib.sha256(repr(key).encode()).hexdigest()[:20],
               "points": len(xyz), "preview_points": len(data), "rgb_available": rgb_available,
               "format": "xyz_rgb_semantic_instance_float32_le", "stride": 8, **groups}
    return {"catalog": catalog, "data": data,
            "term_ids": None if grounded is None else grounded[take].astype("<i4")}


def object_bundle(files, max_points=None):
    key = (tuple(_stamp(p) for p in files), max_points)
    with _LOCK:
        if key not in _CACHE:
            bundle = _build(files, max_points, key)
            if key[0] != tuple(_stamp(p) for p in files):
                raise ValueError("Object files changed while loading")
            _CACHE[key] = bundle
            while len(_CACHE) > 2:
                _CACHE.popitem(last=False)
        _CACHE.move_to_end(key)
        return _CACHE[key]


def load_objects(root, max_points=None):
    return object_bundle(native_files(Path(root)), max_points)


def export_vertices(final, kind, label):
    fields = {"class": "semantic_id", "instance": "instance_id", "term": "grounded_name_id"}
    if kind not in fields or not label.isascii() or not label.isdecimal() or not 0 < int(label) <= 16777216:
        raise ValueError("Invalid object selection")
    vertices = PlyData.read(str(final))["vertex"].data
    if fields[kind] not in vertices.dtype.names:
        raise FileNotFoundError("Object label field unavailable")
    mask = vertices[fields[kind]] == int(label)
    for f in "xyz":
        mask &= np.isfinite(vertices[f])
    if not mask.any():
        raise FileNotFoundError("Object not found")
    stream = io.BytesIO()
    PlyData([PlyElement.describe(vertices[mask], "vertex")], text=False, byte_order="<",
            comments=["Extracted by per-point label; original coordinates and attributes retained."]).write(stream)
    return stream.getvalue()


def export_object(root, kind, label):
    return export_vertices(native_files(Path(root))[0], kind, label)
