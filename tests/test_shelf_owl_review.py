import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from shelf_owl_gate import consensus, view_votes


def box(label, score, coords):
    return {"term": label, "score": score, "box": coords}


def test_case_box_alone_cannot_relabel_wall():
    depth = np.full((80, 100), 1200, "u2")
    pix = np.array([40 * 100 + 50])
    result = view_votes(
        pix,
        depth,
        np.array([True]),
        np.array([False]),
        [box("case", 0.4, [10, 10, 85, 70])],
    )
    assert result["seen"][0] and result["recognized"][0] and not result["vote"][0]


def test_book_context_respects_depth_discontinuity_and_rival():
    depth = np.full((80, 100), 1200, "u2")
    pix = np.array([40 * 100 + 50])
    flags = np.array([False])
    case = box("case", 0.4, [10, 10, 85, 70])
    near = box("books", 0.18, [53, 30, 65, 50])
    assert view_votes(pix, depth, ~flags, flags, [case, near])["vote"][0]
    depth[:, 53:] = 1500
    assert not view_votes(pix, depth, ~flags, flags, [case, near])["vote"][0]
    depth[:] = 1200
    assert not view_votes(
        pix, depth, ~flags, flags, [case, near, box("rival", 0.60, [35, 25, 70, 60])]
    )["vote"][0]


def test_two_cameras_and_front_background_separation_are_both_required():
    stats = {
        k: np.array([v])
        for k, v in {"vote": 2, "veto": 0, "seen": 2, "front": 1, "board": 1}.items()
    }
    geo = {
        k: np.array([v])
        for k, v in {
            "wall_like": False,
            "good_owner": True,
            "bracket": True,
            "off_plane": True,
        }.items()
    }
    assert consensus(stats, geo)[0]
    stats["vote"][0] = 1
    assert not consensus(stats, geo)[0]
    stats["vote"][0] = 2
    geo["wall_like"][0] = True
    assert not consensus(stats, geo)[0]
