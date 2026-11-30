"""Select points by visible class or multiview-grounded free name from a refined map."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData, PlyElement

from natural_semantics import normalized


def select(map_dir, name):
    vertices = PlyData.read(map_dir / "map_labeled.ply")["vertex"].data
    classes = json.loads((map_dir / "classes.json").read_bytes())
    term = normalized(name)
    if not term:
        raise ValueError("Enter an object name")
    visible = np.isin(
        vertices["semantic_id"],
        [int(k) for k, v in classes.items() if normalized(v) == term],
    )
    grounded = np.zeros(len(vertices), bool)
    index = map_dir / "grounded_name_regions.npz"
    if index.exists():
        records = json.loads((map_dir / "grounded_names.json").read_bytes())
        ids = [r["id"] for r in records if normalized(r["term"]) == term]
        if ids:
            with np.load(index, allow_pickle=False) as z:
                grounded[z["index"][np.isin(z["name_id"], ids)]] = True
    return vertices[visible | grounded], {
        "name": name,
        "visible_class_points": int(visible.sum()),
        "grounded_name_points": int(grounded.sum()),
        "total_distinct_points": int((visible | grounded).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional PLY containing just the matching measured points",
    )
    args = parser.parse_args()
    selected, counts = select(args.map, args.name)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            path = Path(tmp) / "selected.ply"
            PlyData([PlyElement.describe(selected, "vertex")]).write(path)
            os.link(path, args.output)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
