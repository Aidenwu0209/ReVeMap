import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from shelf_contours import camera_shape, contour_pixels, propose


def test_near_tangent_depth_fails_incidence_check():
    k = np.array([[300, 0, 4], [0, 300, 4], [0, 0, 1]])
    p = np.array([4 * 9 + 4])
    flat = np.full((9, 9), 1000, dtype="u2")
    assert camera_shape(p, k, flat).tolist() == [True]
    grazing = np.tile(np.arange(9) * 19 + 900, (9, 1)).astype("u2")
    assert camera_shape(p, k, grazing).tolist() == [False]


def test_silhouette_depth_step_must_be_behind_candidate():
    d = np.full((11, 15), 1000, "u2")
    candidate = np.array([5 * 15 + 8])
    anchor = np.array([5 * 15 + 13])
    d[5, 3] = 1200
    assert contour_pixels(candidate, anchor, d)[2].tolist() == [True]
    d[5, 3] = 850
    assert contour_pixels(candidate, anchor, d)[2].tolist() == [False]


def test_two_views_of_a_flat_wall_still_do_not_reinstate_bookcase():
    v = np.zeros(1, dtype=[("semantic_id", "i4")])
    v["semantic_id"] = 1
    cloud = {"inverse": np.array([0])}
    geo = {
        "index": np.array([0]),
        "good_owner": np.array([True]),
        "bracket": np.array([True]),
        "wall_like": np.array([True]),
        "off_plane": np.array([False]),
    }
    e = {
        k: np.array([val])
        for k, val in {
            "support": 2,
            "wall": 0,
            "fresh": 2,
            "open_mask": 0,
            "contour": 2,
            "front": 0,
            "seen": 2,
        }.items()
    }
    q = np.array([2], "i4")
    assert not len(propose(v, q, q, cloud, geo, e)[0])
    e["front"][0] = 2
    assert propose(v, q, q, cloud, geo, e)[1].tolist() == [2]
