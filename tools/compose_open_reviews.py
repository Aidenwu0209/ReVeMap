"""Compose independent semantic reviews of the same open map using their published receipts."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData
from run_heavy_rgbd_review import digest


def compose(source, classes, reviews, destination):
    if destination.exists():
        raise FileExistsError(destination)
    original = PlyData.read(source, mmap="r")
    vertices = original["vertex"].data
    base_words = vertices["semantic_id"]
    if not np.array_equal(base_words, vertices["display_semantic_id"]):
        raise ValueError("Source display and map semantics differ")
    parent = digest(source)
    vocabulary = digest(classes)
    allowed = set(map(int, json.loads(classes.read_bytes())))
    decided = np.array(base_words, copy=True)
    provenance = []
    protected_fields = [
        k
        for k in vertices.dtype.names
        if k not in {"semantic_id", "display_semantic_id"}
    ]
    for path in reviews:
        info = json.loads(path.read_bytes())
        if info["parent_sha256"] != parent or info["classes_sha256"] != vocabulary:
            raise ValueError(f"Review parent or vocabulary mismatch in {path}")
        reviewed = path.with_name("map_labeled.ply")
        if digest(reviewed) != info["map_sha256"]:
            raise ValueError(f"Reviewed map checksum mismatch in {path}")
        result = PlyData.read(reviewed)["vertex"].data
        if result.dtype != vertices.dtype or len(result) != len(vertices):
            raise ValueError("Review geometry must match the source map")
        if any(not np.array_equal(vertices[k], result[k]) for k in protected_fields):
            raise ValueError(
                "A semantic review also changed physical geometry or identity"
            )
        words = result["semantic_id"]
        if not np.array_equal(result["display_semantic_id"], words):
            raise ValueError("Reviewed display and map semantics differ")
        active = words != base_words
        if np.any((decided != base_words) & active & (words != decided)):
            raise ValueError("Independent reviews disagree at the same vertex")
        if not set(np.unique(words[active])).issubset(allowed):
            raise ValueError(
                "A proposed word is absent from the supplied open vocabulary"
            )
        decided[active] = words[active]
        provenance.append(digest(path))
    if len(np.setdiff1d(base_words, decided)) or np.any(
        (vertices["grounded_name_id"] > 0) & (decided != base_words)
    ):
        raise ValueError("Composed output would erase a word or a grounded name")
    document = PlyData.read(source, mmap="c")
    document["vertex"].data["semantic_id"] = document["vertex"].data[
        "display_semantic_id"
    ] = decided
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "map"
        stage.mkdir()
        document.write(stage / "map_labeled.ply")
        shutil.copyfile(classes, stage / "classes.json")
        receipt = {
            "parent_sha256": parent,
            "classes_sha256": vocabulary,
            "map_sha256": digest(stage / "map_labeled.ply"),
            "reviews_sha256": provenance,
            "changed": int((decided != base_words).sum()),
        }
        (stage / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf8"
        )
        stage.rename(destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("classes", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--review",
        type=Path,
        required=True,
        action="append",
        help="Receipt JSON next to a reviewed map_labeled.ply",
    )
    arguments = parser.parse_args()
    print(
        compose(
            arguments.source, arguments.classes, arguments.review, arguments.destination
        )["map_sha256"]
    )
