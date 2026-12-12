import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import surface_assignment as assignment
from object_depth_fusion import fuse_sample_groups, sample_view
from run_object_depth_fusion import recover


def sample(group, label=97, color=102, score=0.92):
    p = np.array([[0.0, 0.0, 2.0]], "f4")
    return (
        p,
        np.full((1, 3), color, "u1"),
        np.array([label]),
        np.array([score]),
        np.array([1]),
        np.array([group]),
        np.array([group + 10]),
        p,
    )


def test_groups_do_not_vote_twice():
    assert fuse_sample_groups([sample(0), sample(0)]) is None
    z = fuse_sample_groups([sample(12), sample(13), sample(12, score=0.5)])
    assert z["views"].tolist() == [2] and z["word"].tolist() == [97]
    assert z["confidence"][0] == pytest.approx(0.92)


def test_two_view_conflicts_abstain():
    assert fuse_sample_groups([sample(1), sample(2, label=71)]) is None
    assert fuse_sample_groups([sample(1), sample(2, color=10)]) is None
    assert fuse_sample_groups([]) is None


def test_measured_edge_rejects_boundary():
    grid = np.ones((8, 8))
    frame = {
        "depth": grid * 1200,
        "semantic": grid.astype(int),
        "instance": grid,
        "confidence": grid,
        "color": np.ones((8, 8, 3)),
    }

    def project():
        return sample_view(
            frame, np.eye(4), np.eye(3), np.array([0, 189]), grid.astype(bool)
        )

    assert project()[2].tolist() == [189]
    frame["depth"][1, 3] = 3500
    assert not len(project()[0])


def test_original_floor_name_and_custom_classes(monkeypatch):
    v = np.zeros(
        2,
        dtype=[
            ("semantic_id", "i4"),
            ("display_semantic_id", "i4"),
            ("instance_id", "i4"),
            ("confidence", "f4"),
        ]
        + [(x, "f4") for x in "xyz"]
        + [(x, "u1") for x in ("red", "green", "blue")],
    )
    v["semantic_id"] = [88, 5]
    a = {
        "word": np.array([43, 43]),
        "owner": np.array([5, 5]),
        "xyz": np.zeros((2, 3)),
        "registered": np.zeros((2, 3)),
        "rgb": np.zeros((2, 3)),
        "confidence": np.ones(2),
    }
    monkeypatch.setattr(
        assignment, "assignments", lambda *args: (np.arange(2), np.arange(2))
    )
    monkeypatch.setattr(assignment, "accepted", lambda *args: np.zeros(2, bool))
    r = assignment.patch(
        v,
        {"88": "Floor", "5": "wall", "43": "vintage video mixer"},
        a,
        labels="preserve_floor",
        geometry="off",
    )
    assert r["index"].tolist() == [1]
    assert r["semantic_id"].tolist() == [43]
    assert v["semantic_id"].tolist() == [88, 5]


def test_unobserved_second_pose_or_rival_cannot_append():
    a = {key: np.ones(4) for key in ["owner", "confidence", "flat"]}
    a["flat"] = np.ones(4, bool)
    a.update(
        ballots=np.full(4, 3),
        scatter=np.full(4, 0.002),
        color=np.full(4, 2),
        close=np.full(4, 0.05),
        gap=np.full(4, 0.025),
        normal_error=np.zeros(4),
        same=np.full(4, 8),
        competing=np.array([0, 0, 1, 0]),
        disagreement=np.array([0.01, np.nan, 0.01, 0.38]),
        spread=np.full(4, 0.01),
    )
    assert assignment.accepted(a, "extended").tolist() == [True, False, False, False]


def test_bad_registration_is_rejected_before_loading():
    with pytest.raises(ValueError, match="registration"):
        recover(np.empty(4), {}, 4, np.empty((4, 3)), {}, {}, [], {}, None, None)
