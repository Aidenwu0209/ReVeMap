"""Write a colored semantic PLY for MeshLab or CloudCompare from a natural map."""
import argparse
import colorsys
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData, PlyElement

# Stable colors across scenes, including categories that have different IDs.
COLORS = {
    "unknown": "494a53", "unlabeled": "aba8ae", "wall": "7f9eb9", "floor": "a89580",
    "chair": "87bb7f", "cabinet": "aa8666", "window": "85c9e9", "curtain": "67aeb2",
    "door": "795457", "table": "b0a35b", "desk": "9ca640", "otherfurniture": "a393bc",
    "box": "ed8b43", "monitor": "c53888", "fan": "007e76", "toolbox": "924ac0",
    "whiteboard": "ded7ab", "lamp": "f8ca6e", "picture": "a96886",
}


def color(name):
    if name in COLORS:
        return tuple(bytes.fromhex(COLORS[name]))
    hue = int.from_bytes(hashlib.sha256(name.encode()).digest()[:2], "big") / 65536
    return tuple(round(v * 255) for v in colorsys.hsv_to_rgb(hue, 0.55, 0.80))


def export(source, output, view):
    if output.exists():
        raise FileExistsError(output)
    names = {int(k): v for k, v in json.loads((source / "natural_classes.json").read_bytes()).items()}
    data = PlyData.read(source / "map_natural_labeled.ply")["vertex"].data
    if view == "native":
        if "native_source_semantic_id" not in data.dtype.names:
            raise ValueError("The source semantic IDs were not recorded in this map")
        data = data[data["native_source_semantic_id"] >= 0]
        names = {int(k): v for k, v in json.loads((source / "native_classes.json").read_bytes()).items()}
    has_product_fields = "benchmark_semantic_id" in data.dtype.names
    base = data["benchmark_semantic_id"] if has_product_fields else data["semantic_id"]
    visible = base.copy()
    if view == "objects":
        visible[:] = data["display_semantic_id"]
    elif view == "native":
        visible = data["native_source_semantic_id"]
    elif view in ("unlabeled", "generic"):
        allowed = {"unknown", "unlabeled"}
        if view == "generic":
            allowed.add("otherfurniture")
        change = np.isin(base, [k for k, name in names.items() if name in allowed])
        visible[change] = data["display_semantic_id"][change]
    elif view != "benchmark":
        raise ValueError(view)
    # semantic_id and conventional RGB in this export both describe what is displayed.
    dtype = [(k, data.dtype[k]) for k in ("x", "y", "z", "red", "green", "blue",
                                           "instance_id", "native_object_id")]
    dtype += [("semantic_id", "<i4"), ("benchmark_semantic_id", "<i4"), ("benchmark_instance_id", "<i4")]
    result = np.empty(len(data), dtype=dtype)
    for key in ("x", "y", "z", "instance_id", "native_object_id"):
        result[key] = data[key]
    result["semantic_id"] = visible
    result["benchmark_semantic_id"] = base
    benchmark_ids = data["benchmark_instance_id"] if has_product_fields else data["instance_id"]
    result["benchmark_instance_id"] = benchmark_ids
    if has_product_fields:
        if view == "native":
            result["instance_id"] = data["native_source_instance_id"]
            result["native_object_id"] = data["native_source_instance_id"]
        elif view == "benchmark":
            result["instance_id"] = benchmark_ids
        elif view == "objects":
            result["instance_id"] = data["instance_id"]
        else:
            result["instance_id"] = np.where(change, data["instance_id"], benchmark_ids)
    palette = np.zeros((max(names) + 1, 3), "u1")
    comments = ["View " + view, "benchmark_instance_id is the closed panoptic instance ID",
                "native_object_id links to native_names.json"]
    for code, name in sorted(names.items()):
        palette[code] = color(name)
        safe_name = name.encode("ascii", errors="backslashreplace").decode()
        comments.append(f"Class {code} {safe_name} {bytes(palette[code]).hex()}")
    rgb = palette[visible]
    for i, ch in enumerate(("red", "green", "blue")):
        result[ch] = rgb[:, i]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "view.ply"
        PlyData([PlyElement.describe(result, "vertex")], comments=comments).write(staged)
        os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True, help="Directory containing map_natural_labeled.ply")
    parser.add_argument("--view", choices=("objects", "unlabeled", "generic", "benchmark", "native"), default="objects")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.map, args.output, args.view)
