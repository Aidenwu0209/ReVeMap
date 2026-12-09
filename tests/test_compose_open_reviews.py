import json
import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compose_open_reviews import compose, digest


def test_composition_checks_conflicts_without_overwriting_the_parent(tmp_path):
    classes = tmp_path / "classes.json"
    classes.write_text('{"1":"wall","2":"bookshelf","3":"chair"}')
    base = tmp_path / "source.ply"
    dtype = [
        (k, "i4")
        for k in (
            "semantic_id",
            "display_semantic_id",
            "instance_id",
            "grounded_name_id",
        )
    ]
    vertices = np.zeros(4, dtype=dtype)
    vertices["semantic_id"] = vertices["display_semantic_id"] = [1, 1, 2, 3]
    vertices["instance_id"] = [1, 2, 3, 4]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(base)
    parent = digest(base)

    def proposal(name, point, word):
        directory = tmp_path / name
        directory.mkdir()
        changed = vertices.copy()
        changed["semantic_id"][point] = changed["display_semantic_id"][point] = word
        target = directory / "map_labeled.ply"
        PlyData([PlyElement.describe(changed, "vertex")]).write(target)
        receipt = directory / "receipt.json"
        receipt.write_text(
            json.dumps(
                {
                    "parent_sha256": parent,
                    "classes_sha256": digest(classes),
                    "map_sha256": digest(target),
                }
            )
        )
        return receipt

    shelf = proposal("shelf", 0, 2)
    contradiction = proposal("chair", 0, 3)
    destination = tmp_path / "combined"
    with pytest.raises(ValueError, match="disagree"):
        compose(base, classes, [shelf, contradiction], destination)
    assert digest(base) == parent and not destination.exists()
    receipt = compose(base, classes, [shelf, shelf], destination)
    assert receipt["changed"] == 1
    result = PlyData.read(destination / "map_labeled.ply")["vertex"].data
    assert np.array_equal(result["instance_id"], vertices["instance_id"])
    assert result["semantic_id"].tolist() == [2, 1, 2, 3]
