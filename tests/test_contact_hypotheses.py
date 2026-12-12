import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from pose_pipeline.scene_graph import build_graph

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from contact_hypotheses import corroborate_near, endpoint_candidates, query_agreement


def graph():
    patch = np.array([[x * 0.055, y * 0.055, 0.0] for x in range(5) for y in range(5)])
    p = np.vstack([patch, patch + [0.27, 0.0, 0.0], patch + [0.63, 0.0, 0.0]])
    ids = np.repeat([3, 7, 11], len(patch))
    return (
        build_graph(
            p,
            ids,
            ids,
            {"0": "unknown", "3": "model", "7": "prototype", "11": "driving surface"},
        ),
        p,
        ids,
    )


def test_unanimous_split_votes_preserve_identity_and_unmatched_samples():
    g, _p, _ids = graph()
    assert endpoint_candidates({7: 42, 3: 42, 0: 5}) == (3, 7)
    assert endpoint_candidates({0: 45, 3: 20, 7: 18}) == ()
    assert endpoint_candidates({3: 7, 7: 7}) == ()
    assert endpoint_candidates({3: 80, 7: 20}) == (3,)
    assert endpoint_candidates({3: 28, 7: 28, 11: 28}) == (3, 7, 11)
    assert query_agreement(g, {3: 27, 7: 25}, {11: 42}, "near") is True
    assert query_agreement(g, {3: 27, 7: 25}, {3: 22}, "near") is None
    assert query_agreement(g, {3: 27, 7: 25}, {11: 42}, "above") is None
    g["edges"] = [e for e in g["edges"] if {e["source"], e["target"]} != {3, 11}]
    assert query_agreement(g, {3: 27, 7: 25}, {11: 42}, "near") is None
    assert query_agreement(g, {3: 27}, {11: 42}, "near") is False
    assert query_agreement(g, {99: 27}, {11: 42}, "near") is None


def test_reject_impossible_endpoint_counts():
    for c in [{3: -1}, {-1: 9}, {2: 1.5}]:
        with pytest.raises(ValueError):
            endpoint_candidates(c)
    g, _, _ = graph()
    with pytest.raises(ValueError):
        query_agreement(g, {3: 23}, {7: 10}, "impossible")


def test_trimming_spurious_bridge_keeps_closer_pairs_without_remapping():
    g, p, ids = graph()
    p[ids == 11, 0] += 0.6
    # Only four far-off vertices remain near the first object.
    p[-4:] = [
        [0.23, 0.1, 0.01],
        [0.22, 0.16, 0.01],
        [0.19, 0.17, 0.01],
        [0.18, 0.23, 0.01],
    ]
    g = build_graph(
        p,
        ids,
        ids,
        {"0": "unknown", "3": "model", "7": "prototype", "11": "driving surface"},
    )
    orig = deepcopy(g)
    assert query_agreement(g, {3: 24}, {11: 57}, "near") is True
    c = corroborate_near(g, p, ids)
    assert g == orig
    assert c["nodes"] == g["nodes"]
    assert query_agreement(c, {3: 24}, {11: 57}, "near") is False
    assert query_agreement(c, {3: 24}, {7: 57}, "near") is True
    assert len(c["near_review"]["withheld"]) > 0


def test_bad_geometry_and_empty_map():
    g, p, ids = graph()
    for points, objects in [(p[:-1], ids), (p, ids * -1), (p + np.nan, ids)]:
        with pytest.raises(ValueError):
            corroborate_near(g, points, objects)
    empty = build_graph(p, ids * 0, ids * 0, {"0": "unknown"})
    assert not corroborate_near(empty, p, ids * 0)["edges"]


def test_vote_query_serialization():
    from contact_hypotheses import answer_counts

    g, _, _ = graph()
    result = answer_counts(g, {"3": 20, "7": 20}, {"11": 17}, "near")
    assert result["source_candidates"] == [3, 7]
    assert result["answer"] is True
    assert answer_counts(g, {"3": 10, "0": 15}, {"11": 21}, "near")["answer"] is None
    for bad in ({"03": 15}, {"3": False}, {"11": -4}):
        with pytest.raises(ValueError):
            answer_counts(g, bad, {"7": 21}, "near")
