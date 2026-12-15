import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from multiview_track_binding import apply_links, assign, count_group, evidence_for_frame
from run_track_binding import updated
from track_geometry import shape_pair, veto


def edge(**kw):
    e = {
        "a": 0,
        "b": 1,
        "word": 91,
        "source": 1,
        "target": 2,
        "size": 2,
        "other": 4,
        "same": 2,
        "split": 0,
        "shared": 24,
        "near": 0.6,
        "touch": 12,
        "rgb": 10,
        "gap": 0.02,
        "covis": 2,
        "dist": 0.02,
    }
    return {**e, **kw}


def test_angular_votes_reject_conflict_and_repeats():
    e = edge(same=0, covis=0, shared=0)
    pair = {0: (42, 12, 0.8), 1: (42, 25, 0.85)}
    count_group([e], [pair, pair, pair])
    assert (e["same"], e["shared"], e["covis"]) == (1, 12, 1)
    count_group([e], [pair])
    assert assign([e], "matched") == [e]
    count_group([e], [pair, {**pair, 1: (46, 15, 0.81)}])
    assert e["split"] == 1 and not assign([e], "matched")


def test_one_depth_ray_is_not_five_measurements():
    frame = {
        "instance": np.ones(8, int),
        "semantic": np.ones(8, int),
        "confidence": np.ones(8),
    }
    slots = np.zeros(8, int)
    assert evidence_for_frame(slots, np.zeros(8, int), frame, {0: 1}) == {}
    assert evidence_for_frame(slots, np.arange(8), frame, {0: 1})[0] == (1, 8, 1.0)
    assert evidence_for_frame(slots, np.arange(8), frame, {0: 2}) == {}


def test_tied_destinations_and_transitive_merges_are_blocked():
    a = edge()
    b = edge(b=2, target=3)
    assert not assign([a, b], "matched")
    c = edge(a=1, b=2, source=2, target=3)
    assert assign([a, c], "matched") == [a]


def test_protect_open_terms_named_devices_and_other_words():
    v = np.array(
        [(91, 1, 0), (91, 1, 0), (91, 2, 0), (92, 1, 0)],
        dtype=[
            ("semantic_id", "i4"),
            ("instance_id", "i4"),
            ("grounded_name_id", "i4"),
        ],
    )
    names = {"91": "woven paper holder", "92": "repair pad"}
    assert apply_links(v, names, [edge()]).tolist() == [2, 2, 2, 1]
    assert v["instance_id"].tolist() == [1, 1, 2, 1]
    with pytest.raises(ValueError):
        apply_links(v, names, [edge(size=4)])
    for protected in ("laptop", "keyboard", "work table", "desk", "monitor"):
        with pytest.raises(ValueError):
            apply_links(v, {**names, "92": protected}, [edge()])
    v["grounded_name_id"][2] = 81
    with pytest.raises(ValueError):
        apply_links(v, names, [edge()])


def test_parallel_surfaces_are_separate_despite_overlapping_projection():
    grid = np.indices((12, 14)).reshape(2, -1).T * 0.05
    pts = np.c_[grid, np.zeros(len(grid))]
    shape = shape_pair(pts, pts + [0, 0, 0.08])
    assert veto(edge(), shape, True) == "parallel_offset"
    assert veto(edge(), shape_pair(pts, pts + [0.04, 0.02, 0]), True) is None
    assert veto(edge(), shape_pair(pts, pts), False) == "insufficient_open_support"
    assert veto(edge(same=3), shape_pair(pts, pts), False) is None


def test_relative_guard_scales_with_noisy_geometry():
    noisy = {
        "thickness": 0.09,
        "transverse": 0.81,
        "parallel": 0.996,
        "radius": 2.1,
        "offset": 0.16,
    }
    assert veto(edge(), noisy, True) is None
    assert veto(edge(), noisy, True, relative=True) == "parallel_offset"
    touching = {**noisy, "offset": 0.03}
    assert veto(edge(), touching, True, relative=True) is None


def test_pose_update_checks_rejected_frames_and_frame_identity():
    original = np.stack([np.eye(4), np.eye(4)])
    poses = {4: original[0], 8: original[1]}
    patch = {
        "frames": np.array([4, 8]),
        "poses": original.copy(),
        "original": original,
        "accepted": np.array([True, False]),
    }
    patch["poses"][0, 0, 3] = 0.01
    assert updated(poses, patch)[4][0, 3] == 0.01
    with pytest.raises(ValueError):
        updated(poses, {**patch, "frames": np.array([4, 4])})
    with pytest.raises(ValueError):
        updated(poses, {**patch, "frames": np.array([4, 9])})
    patch["poses"][1, 0, 3] = 0.02
    with pytest.raises(ValueError):
        updated(poses, patch)
