import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from revemap.temporal_memory import SCHEMA, _check_parts, query_at

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from object_part_memory import partial_support, resolve


def votes():
    rows = []
    for i in (1, 2):
        rows.append(
            {
                "track_id": i,
                "frame_id": 80,
                "group_track": 12,
                "source_frame": 5 * i,
                "confirmed_frame": 40 + 5 * i,
                "prior_return_track": i + 4,
                "pose_inliers": 24,
                "anchors": [[3, 9], [4, 10]],
                "contrast": 108.0,
                "cells": list(range(i, 40 + i)),
                "shape": [10, 10],
                "stride": 4,
            }
        )
    return rows


def histories():
    return {
        1: {5},
        2: {10},
        3: {5, 10},
        4: {5, 10},
        5: {45},
        6: {50},
        9: {80},
        10: {80},
        12: {80},
    }


def partial():
    return dict(resolve(votes(), histories())[0], left_of=[10], right_of=[])


def test_consensus_requires_two_disjoint_histories_and_shared_neighbor():
    rows = votes()
    h = histories()
    assert resolve(rows, h)[0]["cells"] == list(range(2, 41))
    assert not resolve(rows[:1], h)
    h[1].add(10)
    assert not resolve(rows, h)
    rows[1]["anchors"] = [[7, 17], [8, 18]]
    assert not resolve(rows, histories())


def test_reject_inconsistent_and_duplicate_targets():
    rows = votes()
    assert not resolve(rows + [dict(rows[0], group_track=7)], histories())
    rows[1]["cells"] = list(range(20, 60))
    assert not resolve(rows, histories())


def test_pixel_evidence_depth_and_chroma_veto():
    m = np.ones((10, 10), "u1")
    rgb = np.zeros((10, 10, 3), "u1")
    rgb[:5] = 225
    src = {"frame": {"rgb": rgb}, "mask": rgb[:, :, 0] > 0}
    dst = {"frame": {"rgb": rgb}, "mask": m}
    y, x = np.indices((5, 10)).reshape(2, -1)
    ok = np.ones(50, bool)
    assert partial_support((x, y, ok, ok), src, dst)[0].sum() == 50
    assert not partial_support((x, y, x > 3, ok), src, dst)
    rgb[:] = 210
    assert not partial_support((x, y, ok, ok), src, dst)


def test_reject_withdrawn_or_unobserved_partial_evidence():
    ev = {"frame_id": 80, "part_recall": [partial()]}
    confirmed = {(1, 5): 45, (2, 6): 50, (3, 9): 80, (4, 10): 80}
    _check_parts(ev, histories(), confirmed, set())
    with pytest.raises(ValueError):
        _check_parts(ev, histories(), confirmed, {1})
    invalid = deepcopy(ev)
    invalid["part_recall"][0]["witnesses"][1]["source_frame"] = 90
    with pytest.raises(ValueError):
        _check_parts(invalid, histories(), confirmed, set())
    confirmed.pop((2, 6))
    with pytest.raises(ValueError):
        _check_parts(ev, histories(), confirmed, set())


def test_optional_evidence_expires_and_cannot_borrow_future_views():
    def event(f):
        return {
            "frame_id": f,
            "timestamp_us": f * 10,
            "updates": [
                {
                    "track_id": 1,
                    "visibility": "visible_now",
                    "reason": "observed",
                    "last_seen": {"frame_id": f, "score": 0.89, "depth_coverage": 0.9},
                }
            ],
        }

    a = event(5)
    b = event(80)
    c = event(100)
    b.update(updates=[], part_recall=[partial()])
    m = {
        "schema": SCHEMA,
        "query": "violet jewelry box",
        "scene": "room",
        "frames": [a, b, c],
    }

    def query(f):
        return query_at(m, frame_id=f, track_id=1, evidence_limit=2)["objects"][0]

    assert "part_recall" not in query(79)
    assert query(80)["part_recall"] == partial()
    held = query(81)
    assert held["visibility"] == "last_seen"
    assert "part_recall" not in held and held["last_seen"]["frame_id"] == 5
    assert [r["kind"] for r in held["memory_views"]] == ["part_recall", "observation"]
    held["memory_views"][0]["evidence"]["cells"].clear()
    assert query(81)["memory_views"][0]["evidence"]["cells"]
    assert query_at(m, timestamp_us=810, track_id=1, evidence_limit=2)["objects"][
        0
    ] == query(81)
    assert "memory_views" not in query_at(m, frame_id=81)["objects"][0]
    with pytest.raises(ValueError):
        query_at(m, frame_id=81, evidence_limit=-1)
