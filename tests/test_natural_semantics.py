import json
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_semantic_view import export
from natural_semantics import candidate


def object_record(labels):
    return {"instance_id": 7, "semantic_id": 21, "vlm_name": "monitor", "evidence": [
        {"frame_id": fid, "valid": True, "executed": True, "candidate_instance_id": 7,
         "sam_class_id": 21, "visible_points": 100, "projected_instance_share": 1,
         "label": label} for fid, label in labels
    ]}


def test_consensus_requires_distinct_observations_and_consistent_object_type():
    good = [(0, "monitor"), (5, "computer monitor"), (10, "monitor")]
    assert candidate(object_record(good), "monitor")[0] == "monitor"
    assert candidate(object_record(good), "curtain") is None
    assert candidate(object_record(good[:1] * 3), "monitor") is None
    assert candidate(object_record(good + [(20, "lamp"), (25, "desk")]), "monitor") is None


def test_visible_ids_and_vertex_colors_use_the_same_view(tmp_path):
    fields = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    fields += [(k, "i4") for k in ("semantic_id", "instance_id", "display_semantic_id", "native_object_id")]
    v = np.zeros(3, fields)
    v["semantic_id"] = [1, 20, 21]
    v["display_semantic_id"] = 22
    v["instance_id"] = [13, 14, 15]
    v["native_object_id"] = 7
    PlyData([PlyElement.describe(v, "vertex")]).write(tmp_path / "map_natural_labeled.ply")
    (tmp_path / "natural_classes.json").write_text(json.dumps(
        {1: "wall", 20: "otherfurniture", 21: "unlabeled", 22: "monitor"}))
    choices = {"benchmark": [1, 20, 21], "objects": [22, 22, 22],
               "unlabeled": [1, 20, 22], "generic": [1, 22, 22]}
    for mode, expected in choices.items():
        out = tmp_path / (mode + ".ply")
        export(tmp_path, out, mode)
        rendered = PlyData.read(out)["vertex"].data
        assert rendered["semantic_id"].tolist() == expected
        assert np.array_equal(rendered["benchmark_semantic_id"], v["semantic_id"])
        assert np.array_equal(rendered["instance_id"], v["instance_id"])
        assert (rendered["red"] == 0xc5).tolist() == [code == 22 for code in expected]
