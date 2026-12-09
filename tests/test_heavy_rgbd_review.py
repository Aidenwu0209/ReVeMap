"""Regression checks for open words, owner compatibility and cameras without shared vocabulary."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from heavy_rgbd_association import compatible_owner
from heavy_rgbd_camera import project_ballots
from heavy_rgbd_policy import review


def test_empty_visual_vocabulary_abstains():
    dtype = [(key, "f4") for key in ("x", "y", "z")] + [
        (key, "u1") for key in ("red", "green", "blue")
    ]
    v = np.zeros(3, dtype=dtype)
    v["x"] = [0.0, 0.025, 0.13]
    result = project_ballots(
        v,
        None,
        [],
        None,
        [],
        None,
        {"0": "floor"},
        {"0": "unknown", "1": "acoustic panel"},
    )
    assert len(result["inverse"]) == 3
    assert result["votes"].sum() == 0 and not result["seen"].any()


def test_new_thing_class_requires_support_inside_owner():
    data = np.zeros(128, dtype=[("semantic_id", "i4"), ("instance_id", "i4")])
    data["semantic_id"] = 1
    data["instance_id"] = 7
    classes = {"0": "unknown", "1": "chair", "2": "cabinet"}
    proposed = data["semantic_id"].copy()
    proposed[:5] = 2
    np.testing.assert_array_equal(
        compatible_owner(data, classes, proposed), data["semantic_id"]
    )
    data["semantic_id"][40:90] = 2
    current = data["semantic_id"].copy()
    current[:5] = 2
    np.testing.assert_array_equal(compatible_owner(data, classes, current), current)


def test_protect_open_word_and_its_previous_ownership(monkeypatch):
    import heavy_rgbd_policy as policy

    v = np.array(
        [(1, 0), (2, 0), (2, 9)], dtype=[("semantic_id", "i4"), ("instance_id", "i4")]
    )
    monkeypatch.setattr(
        policy, "reviewed_labels", lambda *args: np.array([3, 3, 2], dtype="i4")
    )
    monkeypatch.setattr(policy, "extend", lambda *args: np.array([9, 9, 9], dtype="i4"))
    labels, ids = review(
        v,
        {"0": "unknown", "1": "handmade lamp", "2": "cabinet", "3": "chair"},
        {"0": "unknown", "2": "cabinet", "3": "chair"},
        {},
        {},
        {},
        3,
        anchors={},
    )
    np.testing.assert_array_equal(labels, [1, 3, 2])
    np.testing.assert_array_equal(ids, [0, 9, 9])
