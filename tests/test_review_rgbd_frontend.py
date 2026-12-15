import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compose_observation_review import compose
from owner_mask_core import off_plane, owner_surface, supported
from review_rgbd_frontend import review_scene
from structure_witness import eligible_projection
from supported_reprojection import complete_view

NAMES = {
    "1": "wall",
    "2": "floor",
    "3": "table",
    "4": "handmade blue vase",
    "5": "unknown",
    "6": "keyboard",
}


def make(n):
    return np.zeros(
        n,
        dtype=[
            ("semantic_id", "i4"),
            ("instance_id", "i4"),
            ("grounded_name_id", "i4"),
            ("naming_support", "f4"),
        ],
    )


def test_reprojection_does_not_replace_visible_or_occluded_samples():
    base = np.array([[1, -1, -1, -1, -1]])
    cand = np.array([[0, 0, 0, 1, 0]])
    depth = np.ones((1, 5))
    z = depth.copy()
    z[0, 2] = 1.2
    rgb = np.zeros((1, 5, 3), "u1")
    colors = np.array([[0, 0, 0], [255, 200, 150]], "u1")
    eligible = np.array([[1, 1, 1, 1, 0]], bool)
    out = complete_view(base, cand, depth, z, depth, rgb, colors, eligible=eligible)
    assert out.tolist() == [[1, 0, -1, -1, -1]] and base[0, 1] == -1


def test_open_name_and_table_holes():
    labels = np.array([3, 4, 1, 2, 1])
    structure = np.array([0, 0, 1, 1, 1], bool)
    assert eligible_projection(
        labels, NAMES, structure, np.array([3, 0, 1, 1, 0]), np.array([0, 0, 0, 1, 0])
    ).tolist() == [False, True, True, False, False]


def test_attach_to_surviving_owner_and_protect_grounded_name():
    v = make(6)
    v["semantic_id"] = [4, 4, 4, 4, 4, 6]
    v["instance_id"] = [8, 5, 0, 0, 0, 2]
    v["grounded_name_id"][3] = 3
    w = v["semantic_id"].copy()
    first = w, np.array([8, 5, 8, 8, 8, 2])
    second = w, np.array([8, 5, 8, 8, 5, 2])
    labels, owners, data = compose(
        v,
        NAMES,
        6,
        np.zeros((6, 3)),
        np.array([5, 5, 0, 0, 0, 2]),
        first,
        w,
        other_mask=second,
    )
    assert np.array_equal(w, labels)
    assert owners.tolist() == [5, 5, 5, 0, 0, 2]
    assert data["attached"] == 1
    with pytest.raises(ValueError):
        compose(v, NAMES, 6, np.zeros((6, 3)), np.array([5, 8, 0, 0, 0, 2]), first, w)


def test_plane_rejects_floor_leakage():
    xy = np.indices((8, 8)).reshape(2, -1).T * 0.012
    floor = np.c_[xy, np.zeros(64)]
    pts = np.vstack(
        (
            floor,
            [[0.05, 0.05, 0.005], [0.05, 0.05, 0.045]],
            np.tile([0.05, 0.05, 0.04], (112, 1)),
        )
    )
    v = make(len(pts))
    v["semantic_id"] = 2
    v["semantic_id"][66:] = 4
    v["instance_id"][64:] = 1
    prop = owner_surface(v, NAMES)
    assert prop[64:66].tolist() == [4, 4]
    assert np.flatnonzero(off_plane(v, pts, prop, NAMES)).tolist() == [65]
    assert not supported(prop, 2, 2, 1).any()


def test_no_frame_or_out_of_bounds_stream():
    with pytest.raises(ValueError, match="Invalid measured"):
        review_scene(make(1), NAMES, np.zeros((1, 3)), [(0, 2, {})], None, None, [], {})
    with pytest.raises(ValueError, match="No selected"):
        review_scene(make(2), NAMES, np.zeros((2, 3)), [(0, 1, {})], None, None, [], {})
