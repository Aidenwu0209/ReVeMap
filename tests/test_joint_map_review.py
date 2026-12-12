import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from joint_scene_inference import choose_terms, infer_graph
from run_joint_map_review import make_grid
from scene_partition import joint_partition, select_partition


def test_apart_cannot_be_bypassed_by_third_fragment():
    costs = {(4, 5): 3.0, (5, 9): 1.0, (4, 9): 1.5}
    assert joint_partition(costs, {(4, 9)}) == [(4, 5)]
    assert joint_partition(costs, set()) == sorted(costs)
    del costs[(4, 9)]
    assert joint_partition(costs, set()) == [(4, 5)]


def test_one_open_mask_cannot_override_neighbor_conflict():
    vertices = np.array(
        [(12, 33), (15, 33), (12, 35)],
        dtype=[("instance_id", "i4"), ("semantic_id", "i4")],
    )
    pair = {
        "source": 12,
        "target": 15,
        "word": 33,
        "coverage": 0.55,
        "overlap": 0.1,
        "color": 5,
        "inside": 0.91,
        "small": 30,
        "large": 55,
        "co": 2,
        "smooth": 0,
        "ancestry": 0.0,
        "common": 2,
        "union": 3,
        "native": 0,
    }

    def run(apart):
        return select_partition(vertices, [pair], apart, "supported")[0].tolist()

    assert run(set()) == [12, 15, 12]
    pair["native"] = 2
    assert run(set()) == [15, 15, 12]
    assert run({(12, 15)}) == [12, 15, 12]


def test_open_term_is_not_erased_or_overwritten_by_one_vote():
    words = np.array([15, 15, 33, 44])
    evidence = {
        "index": np.arange(4),
        "word": np.array([33, 33, 33, 33]),
        "background": np.array([True, True, False, False]),
        "purity": np.ones(4),
        "plane": np.zeros(4, bool),
        "votes": np.array([1, 3, 3, 3]),
        "spatial": np.ones(4),
        "delta": np.ones(4),
        "against": np.zeros(4),
    }
    assert choose_terms(words, evidence, "coherent").tolist() == [15, 33, 33, 44]
    evidence["against"][1] = 0.5
    assert np.array_equal(choose_terms(words, evidence, "coherent"), words)


def test_camera_grid_and_positive_owner_have_protected_neighbors():
    vertices = np.zeros(
        12,
        dtype=[(k, "i4") for k in ["semantic_id", "instance_id", "grounded_name_id"]],
    )
    v = vertices["semantic_id"]
    v[:] = 32
    v[0] = v[1] = 1
    vertices["instance_id"] = 42
    vertices["grounded_name_id"][0] = 1
    classes = {"1": "wall", "32": "folding easel"}
    bank = {
        "votes": np.full(12, 3),
        "term": np.full(12, 32),
        "prob": np.ones(12),
        "share": np.ones(12),
    }
    geometry = dict(
        bank,
        xyz=np.column_stack([np.arange(12) * 0.01, np.zeros((12, 2))]),
        rgb=np.ones((12, 3)),
        inverse=np.arange(12),
    )
    anchors = {k: np.zeros(12, bool) for k in ("floor_plane", "wall_plane")}
    measured = {
        k: np.zeros(0, "i4") for k in ("cell", "word", "owner", "votes", "share")
    }
    d = make_grid(geometry, anchors, bank, bank, measured)
    ev = infer_graph(vertices, classes, d)
    assert ev["neighbors"] > 0
    assert 0 not in ev["index"]
    assert 1 in ev["index"]
    with pytest.raises(ValueError, match="iteration"):
        infer_graph(vertices, classes, d, steps=0)
    with pytest.raises(ValueError, match="geometry|Grid"):
        infer_graph(vertices[:-1], classes, d)
    measured["cell"] = np.array([1, 1])
    with pytest.raises(ValueError, match="single"):
        make_grid(geometry, anchors, bank, bank, measured)
