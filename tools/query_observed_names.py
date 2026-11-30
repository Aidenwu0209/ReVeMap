"""Select points by visible class or multiview-grounded free name from a refined map."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData, PlyElement

from natural_semantics import normalized


def select(map_dir, name, include_related=False):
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
    paired = np.zeros(len(vertices), bool)
    related = np.zeros(len(vertices), bool)
    paired_index = map_dir / "corroborated_regions.npz"
    if paired_index.is_file():
        from overlapping_names import KEYS
        receipt = json.loads((map_dir / "result.json").read_bytes())
        objects = receipt["display"]["corroborating_names"]["objects"]
        # Multiple 3D tracks can extend an existing instance. Only expose a term
        # under that shared ID when every contributing track witnessed the term.
        terms_by_id = {}
        for obj in objects:
            identity = (obj["instance_id"], normalized(obj["term"]))
            observed = set(obj["observed_names"])
            terms_by_id[identity] = terms_by_id.get(identity, observed) & observed
        class_ids = {normalized(v): int(k) for k, v in classes.items()}
        with np.load(paired_index, allow_pickle=False) as z:
            for (instance_id, concept), observed in terms_by_id.items():
                use_family = include_related and KEYS.get(term) == concept
                if concept in class_ids and (term in observed or use_family):
                    hits = (z["instance_id"] == instance_id) & (z["label_id"] == class_ids[concept])
                    if term in observed:
                        paired[z["index"][hits]] = True
                    elif use_family:
                        related[z["index"][hits]] = True
    index = map_dir / "grounded_name_regions.npz"
    if index.exists():
        records = json.loads((map_dir / "grounded_names.json").read_bytes())
        ids = [r["id"] for r in records if normalized(r["term"]) == term]
        if ids:
            with np.load(index, allow_pickle=False) as z:
                grounded[z["index"][np.isin(z["name_id"], ids)]] = True
    selected = visible | grounded | paired | related
    return vertices[selected], {
        "name": name,
        "visible_class_points": int(visible.sum()),
        "grounded_name_points": int(grounded.sum()),
        "corroborated_name_points": int(paired.sum()),
        "related_family_points": int(related.sum()),
        "total_distinct_points": int(selected.sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--include-related", action="store_true",
                        help="Also include measured points labeled with the shared concept, such as display when querying monitor.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional PLY containing just the matching measured points",
    )
    args = parser.parse_args()
    selected, counts = select(args.map, args.name, args.include_related)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            path = Path(tmp) / "selected.ply"
            PlyData([PlyElement.describe(selected, "vertex")]).write(path)
            os.link(path, args.output)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
