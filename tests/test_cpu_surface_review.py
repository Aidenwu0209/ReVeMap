import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from camera_label_guard import checked_candidates
from measured_object_layer import confirm_measured_parts
from surface_graph import surface_proposals
from surface_view_check import path_quality, select_positions


def test_raw_path_votes_require_depth_continuity_and_independent_positions():
    depth = np.full((8, 25), 1200, dtype="u2")
    rgb = np.full((8, 25, 3), 80, dtype="u1")
    a, b = np.array([2]), np.array([18])
    assert np.isfinite(path_quality(a, b, depth, rgb)[0])
    depth[0, 10] = 900
    assert np.isinf(path_quality(a, b, depth, rgb)[0])
    poses = {i: np.eye(4) for i in [0, 1, 2, 3]}
    for i, offset in enumerate([0, 0.03, 0.14, 0.35]):
        poses[i][0, 3] = offset
    assert select_positions(poses, {2}) == [0, 3]


def test_view_vote_preserves_specific_words_and_existing_owners():
    # An open-vocabulary seed is always retained even if most nearby points are native vocabulary.
    coords = np.array([(x * 0.025, y * 0.025, 0) for y in range(14) for x in range(14)])
    dtype = (
        [(k, "f4") for k in ("x", "y", "z")]
        + [(k, "u1") for k in ("red", "green", "blue")]
        + [(k, "i4") for k in ("semantic_id", "instance_id")]
    )
    v = np.zeros(len(coords), dtype=dtype)
    for i, k in enumerate(("x", "y", "z")):
        v[k] = coords[:, i]
    v["instance_id"] = 23
    v["semantic_id"] = 7
    v["semantic_id"][100] = 92
    v["semantic_id"][[86, 0]] = 0
    v["x"][0] = -4  # An unsupported unknown measurement remains in the vocabulary.
    v["instance_id"][86] = 0
    classes = {"0": "unknown", "7": "desk", "92": "handmade ocarina"}
    ix, terms, owners = surface_proposals(v, classes, ["desk"], len(v))
    assert 100 not in ix
    hole = np.flatnonzero(ix == 86)
    assert hole.size == 1 and terms[hole[0]] == 7 and owners[hole[0]] == 23
    assert np.all(
        owners[v["instance_id"][ix] > 0]
        == v["instance_id"][ix][v["instance_id"][ix] > 0]
    )
    q = (np.array([86]), np.array([7]), np.array([23]))
    no = np.array([0])
    assert (
        len(checked_candidates(v, classes, q, np.array([[1, 0, 0]]), no, no, True)[0])
        == 0
    )
    assert checked_candidates(v, classes, q, np.array([[2, 0, 0]]), no, no, True)[
        0
    ].tolist() == [86]


def test_part_requires_consistent_faces_and_preserves_first_round():
    v = np.array([(8, 33)] * 20, dtype=[("instance_id", "i4"), ("semantic_id", "i4")])
    dtype = [(k, "f4") for k in ("x", "y", "z", "witness_depth_error")] + [
        (k, "i4")
        for k in (
            "auto_apply",
            "views",
            "branch",
            "source_frame",
            "witness_frame",
            "source_label",
            "surface_semantic_id",
            "semantic_id",
            "instance_id",
            "object_name_id",
        )
    ]
    patch = np.zeros(20, dtype=dtype)
    patch["views"] = 2
    patch["witness_frame"] = 10
    patch["source_label"] = 33
    patch["surface_semantic_id"] = 33
    patch["instance_id"] = 8
    patch["object_name_id"] = 75
    patch["semantic_id"] = 75
    patch["auto_apply"][0] = 1
    poses = {i: np.eye(4) for i in (0, 10, 20)}
    poses[0][2, 3] = poses[10][2, 3] = 1
    poses[20][2, 3] = -1
    src = patch.copy()
    confirm_measured_parts(
        src, v, [(0, len(v), poses)], {"33": "etched panel"}, {"etched panel"}
    )
    assert np.all(src["auto_apply"] == 1) and np.all(src["semantic_id"][1:] == 33)
    assert src["semantic_id"][0] == 75 and np.all(src["object_name_id"] == 75)
    patch["witness_frame"][1] = 20
    expected = patch.copy()
    confirm_measured_parts(
        patch, v, [(0, len(v), poses)], {"33": "etched panel"}, {"etched panel"}
    )
    assert np.array_equal(patch, expected)
