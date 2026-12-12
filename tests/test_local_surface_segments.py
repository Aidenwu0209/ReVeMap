import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from local_surface_segments import proposals, refine

WORDS = {"1": "wall", "83": "wicker travel case"}


def sample():
    fields = [(k, "f4") for k in ("x", "y", "z", "confidence")] + [
        (k, "u1") for k in ("red", "green", "blue")
    ]
    fields += [
        (k, "i4")
        for k in (
            "instance_id",
            "semantic_id",
            "grounded_name_id",
            "native_source_semantic_id",
            "native_source_instance_id",
        )
    ]
    pts = np.zeros(230, dtype=fields)
    xyz = np.random.default_rng(42).uniform(-0.06, 0.06, (len(pts), 3))
    for k, x in zip("xyz", xyz.T):
        pts[k] = x
    for k in "xyz":
        pts[k][:2] = 0
    pts["semantic_id"] = 83
    pts["instance_id"] = 9
    pts["instance_id"][:2] = 0
    pts["native_source_semantic_id"] = 18000739
    pts["native_source_instance_id"] = 952301
    pts["confidence"] = 0.9
    return pts


def test_random_walk_preserves_original_geometry_and_open_word():
    pts = sample()
    pts["grounded_name_id"][1] = 8
    before = pts.copy()
    p = refine(pts, WORDS, assign_foreground=True)
    assert p["index"].tolist() == [0]
    assert p["instance_id"].tolist() == [9] and p["semantic_id"].tolist() == [83]
    assert np.array_equal(pts, before)


@pytest.mark.parametrize(
    "key,value",
    [
        ("red", 255),
        ("native_source_instance_id", 38),
        ("native_source_semantic_id", 7),
        ("x", 0.6),
        ("confidence", 0.0),
    ],
)
def test_no_extension_over_disagreement(key, value):
    pts = sample()
    pts[key][:2] = value
    assert len(refine(pts, WORDS, assign_foreground=True)["index"]) == 0


def test_nearby_object_vetoes_ambiguous_assignment():
    pts = sample()
    pts["instance_id"][-1] = 15
    assert len(refine(pts, WORDS, assign_foreground=True)["index"]) == 0
    with pytest.raises(ValueError, match="rounds"):
        proposals(pts, WORDS, rounds=0)


def edges():
    n = 230
    return {
        "grid": {"inverse": np.arange(n)},
        "plane": np.zeros(n, bool),
        "masks": {
            "pairs": np.array([[0, 9, 83]]),
            "votes": np.array([3]),
            "seen": np.array([4]),
        },
        "fresh": {"term": np.full(n, 83), "share": np.ones(n), "votes": np.ones(n)},
    }


def test_protect_structures_and_last_open_name():
    pts = sample()
    pts["semantic_id"][:2] = 1
    e = edges()
    p = refine(pts, WORDS, edge_inputs=e)
    assert (
        p["index"].tolist() == [0]
        and p["old_word"][0] == 1
        and p["semantic_id"][0] == 83
    )
    pts["semantic_id"][1] = 83
    assert not len(refine(pts, WORDS, edge_inputs=e)["index"])
    pts["semantic_id"][1] = 1
    e["plane"][0] = True
    assert not len(refine(pts, WORDS, edge_inputs=e)["index"])
    e["plane"][0] = False
    e["fresh"]["share"][0] = 0.2
    assert not len(refine(pts, WORDS, edge_inputs=e)["index"])


def test_bad_grid_fails_before_any_edits():
    e = edges()
    e["grid"]["inverse"][0] = -1
    with pytest.raises(ValueError, match="grid"):
        refine(sample(), WORDS, edge_inputs=e)


def test_an_unclaimed_object_between_two_boxes_stays_separate():
    # Two reliable sides with an unowned third box in the gap.
    v = sample()
    left = v[2:].copy()
    right = left.copy()
    right["instance_id"] = 27
    left["x"] -= 0.25
    right["x"] += 0.25
    center = v[:21].copy()
    center["x"] = np.linspace(-0.19, 0.19, 21)
    center["y"] = center["z"] = 0
    center["instance_id"] = 0
    pts = np.concatenate([left, center, right])
    old = refine(pts, WORDS, assign_foreground=True, guard_components=False)
    assert set(old["instance_id"]) == {9, 27}
    revised = refine(pts, WORDS, assign_foreground=True)
    assert len(revised["index"]) == 0
    with pytest.raises(ValueError, match="coverage"):
        refine(pts, WORDS, assign_foreground=True, min_component_coverage=2)
