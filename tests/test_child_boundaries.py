from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import complete_child_boundaries as completion


def test_named_screen_keeps_its_open_word_and_other_monitors_keep_their_id(monkeypatch):
    dtype = [("instance_id", "i4"), ("semantic_id", "i4")] + [
        (k, "u1") for k in ("red", "green", "blue")
    ]
    points = np.zeros(7, dtype=dtype)
    points["instance_id"] = [7, 7, 0, 42, 0, 0, 7]
    points["semantic_id"] = [1, 1, 3, 3, 4, 5, 1]
    xyz = np.zeros((7, 3), "f4")
    xyz[:, 0] = [0, .03, .025, .03, .04, .02, .3]
    patch = {
        "index": np.array([0]), "instance_id": np.array([8]), "semantic_id": np.array([2]),
        "parent_instance_id": np.array([7]), "previous_semantic_id": np.array([1]),
    }
    obj = {"instance_id": 8, "parent_instance_id": 7, "parent_label": "table", "vertices": 1}
    labels = {"1": "table", "2": "laptop", "3": "monitor", "4": "unknown", "5": "wall"}
    monkeypatch.setattr(completion, "witnessed_additions", lambda seed, offered, *other: offered)
    result = completion.extend_child_boundaries(
        points, labels, patch, [obj], xyz, xyz, [], None, None, {}, None
    )
    assert result["index"].tolist() == [0, 1, 2, 4]
    assert result["semantic_id"].tolist() == [2, 2, 3, 2]
    assert obj["boundary_vertices"] == 3


def test_photometric_witness_rejects_occluded_and_wrong_color_points():
    k = np.eye(4)
    k[0, 0] = k[1, 1] = 4
    k[:2,2] = 3
    sensor = SimpleNamespace(k=k)
    xyz = np.array([[0,0,1.0], [0,0,1.2], [0,0,1.0]])
    rgb = np.full((7,7,3), 100, "u1")
    colors = np.array([[100]*3, [100]*3, [190]*3], "i2")
    depth = np.full((7,7), 1000, "u2")
    rows,_ = completion.image_supported_rows(
        np.arange(3), xyz, colors, [(0,3,{4:np.eye(4)})], 4, sensor, depth, rgb
    )
    assert rows.tolist() == [0]
