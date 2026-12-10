"""Regression checks for physical ownership, protected words and sparse input IDs."""

import sys
from pathlib import Path

import numpy as np
import pytest

tools = Path(__file__).resolve().parents[1] / "tools"
if tools.is_dir():
    sys.path.insert(0, str(tools))
from heavy_rgbd_camera import voxel_grid
from instance_fragment_review import refine
from run_instance_fragment_review import validate


def sample_map():
    dtype = [(c, "f4") for c in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")]
    dtype += [
        (name, "i4")
        for name in (
            "semantic_id",
            "display_semantic_id",
            "instance_id",
            "native_source_instance_id",
            "native_object_id",
            "grounded_name_id",
        )
    ]
    v = np.zeros(32, dtype=dtype)
    v["x"] = np.arange(32) * 0.008
    v["semantic_id"] = 3
    v["semantic_id"][-1] = 28000
    v["display_semantic_id"] = v["semantic_id"]
    v["instance_id"][:20] = 900000111
    v["native_object_id"] = v["native_source_instance_id"] = 1900000113
    v["grounded_name_id"][-2] = 17
    _, _, inverse, xyz, _, _ = voxel_grid(v)
    n = len(xyz)
    fresh = {
        "term": np.full(n, 3),
        "votes": np.full(n, 2),
        "share": np.ones(n),
        "prob": np.ones(n),
    }
    obs = {
        "cell": np.arange(n),
        "word": np.full(n, 3),
        "owner": np.full(n, 900000111),
        "votes": np.full(n, 2),
        "share": np.ones(n),
    }
    return (
        v,
        {"3": "chair", "28000": "custom lab fixture"},
        {"inverse": inverse, "xyz": xyz},
        fresh,
        obs,
    )


def test_sparse_owner_ids_and_protected_words():
    vertices, classes, geom, fresh, obs = sample_map()
    pairs = {"same": [], "separate": []}
    validate(vertices, classes, geom, fresh, obs, pairs)
    out, audit = refine(vertices, classes, geom["inverse"], fresh, obs, pairs)
    assert audit["changed_vertices"] == 10
    assert np.all(out[:30] == 900000111)
    assert np.all(out[-2:] == 0)
    assert np.all(vertices["instance_id"][20:] == 0)


def test_evidence_from_a_different_grid_fails():
    vertices, classes, geom, fresh, obs = sample_map()
    geom["inverse"] = geom["inverse"][::-1]
    with pytest.raises(ValueError, match="geometry and vertex order"):
        validate(vertices, classes, geom, fresh, obs, {"same": [], "separate": []})


def test_connected_consensus_keeps_open_names_and_sparse_ids():
    from consensus_instance_review import refine_consensus

    vertices, vocab, geometry, fresh, obs = sample_map()
    vertices["instance_id"][:24] = 900000111
    out, notes = refine_consensus(
        vertices, vocab, geometry["inverse"], fresh, obs, {"same": [], "separate": []}
    )
    assert notes["changed_vertices"] == 6
    assert np.all(out[:30] == 900000111)
    assert np.all(out[-2:] == 0)
    vocab["3"] = "desk"
    protected, _ = refine_consensus(
        vertices, vocab, geometry["inverse"], fresh, obs, {"same": [], "separate": []}
    )
    assert np.array_equal(protected, vertices["instance_id"])
