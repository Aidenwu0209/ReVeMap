import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from shelf_boundary_review import geometry, propose, rgbd_links


def fixture():
    cls = {"0": "unknown", "1": "wall", "2": "bookshelf", "3": "woven basket"}
    v = np.zeros(
        4,
        dtype=[
            ("semantic_id", "i4"),
            ("instance_id", "i4"),
            ("grounded_name_id", "i4"),
        ],
    )
    v["semantic_id"] = [2, 1, 1, 3]
    v["instance_id"] = [19, 19, 19, 20]
    v["grounded_name_id"][2] = 3
    prior = np.array([2, 2, 2, 2], "i4")
    g = {
        "inverse": np.arange(4),
        "xyz": np.array([[0, 0, 0], [0.035, 0, 0], [0.06, 0, 0], [0.08, 0, 0]]),
        "rgb": np.full((4, 3), 120),
    }
    geo = geometry(v, prior, prior, cls, g)
    ballots = {
        k: np.zeros(4, "u2")
        for k in ("support", "wall", "fresh", "open_mask", "rgbd_link", "seen")
    }
    ballots["seen"][:] = 3
    return v, prior, g, geo, ballots


def test_requires_separate_semantic_cameras_and_retains_literal_names():
    v, p, g, geo, e = fixture()
    assert geo["index"].tolist() == [1]
    e["support"][1] = 1
    e["fresh"][1] = 1
    assert len(propose(v, p, p, g, geo, e)[0]) == 0
    e["support"][1] = 2
    ix, term = propose(v, p, p, g, geo, e)
    assert ix.tolist() == [1] and term.tolist() == [2]
    assert v["instance_id"].tolist() == [19, 19, 19, 20]


def test_wall_veto_leaves_ambiguous_surface_in_place():
    v, p, g, geo, e = fixture()
    e["support"][1] = 2
    e["wall"][1] = 1
    e["open_mask"][1] = 2
    assert len(propose(v, p, p, g, geo, e)[0]) == 0


def test_rgbd_path_rejects_occlusion_even_when_color_matches():
    rgb = np.full((2, 7, 3), 160, "u1")
    d = np.full((2, 7), 1200, "u2")
    a, b = np.array([1]), np.array([5])
    valid = np.array([True])
    assert rgbd_links(a, b, valid, valid, d, rgb).tolist() == [True]
    d[0, 3] = 920
    assert rgbd_links(a, b, valid, valid, d, rgb).tolist() == [False]


def test_literal_only_input_has_no_shelf_repair():
    v, p, g, _geo, _e = fixture()
    v["semantic_id"][:] = 3
    assert (
        geometry(
            v,
            p,
            p,
            {"0": "unknown", "1": "wall", "2": "bookshelf", "3": "woven basket"},
            g,
        )
        is None
    )
