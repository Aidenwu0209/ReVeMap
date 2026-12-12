import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from owner_component_split import component_codes, split
from physical_owner_hypotheses import associate, observe, resolve


def points(n=90):
    fields = (
        [(k, "f4") for k in "xyz"]
        + [(k, "u1") for k in ("red", "green", "blue")]
        + [
            (k, "i4")
            for k in (
                "semantic_id",
                "instance_id",
                "grounded_name_id",
                "native_source_instance_id",
            )
        ]
    )
    v = np.zeros(n, dtype=fields)
    v["instance_id"][:20] = 67
    v["instance_id"][20:] = 32
    v["semantic_id"] = 1072
    v["x"] = np.arange(n) % 20 * 0.005
    v["z"] = 1.0
    return v


def frame_votes(cut=False):
    return np.array(
        [
            [g, g * 12, src, obj, 0 if not src else (obj if cut else 1), 12]
            for g in range(3)
            for src in (0, 1, 2)
            for obj in (1, 2)
        ]
    )


LABELS = np.array([[1072, 67], [1072, 32]])
EMPTY = np.empty((0, 6), dtype="i4")
CLASSES = {"1072": "portable air circulator"}


def test_fusion_keeps_words_and_honors_veto():
    v = points()
    v["semantic_id"][0] = 100
    original = v.copy()
    ids, events = associate(v, CLASSES, LABELS, frame_votes(), EMPTY)
    assert len(events) == 1 and events[0]["shared"] == 3
    assert ids[0] == 67 and np.all(ids[1:] == 32)
    assert np.array_equal(v, original)
    assert not associate(v, CLASSES, LABELS, frame_votes(), EMPTY, [(32, 67, 1)])[1]
    assert not associate(v, CLASSES, LABELS, frame_votes(True), EMPTY)[1]


@pytest.mark.parametrize(
    "name", ["keyboard", "laptop", "table", "desk", "display", "computer"]
)
def test_protected_owner(name):
    v = points()
    assert not associate(v, {"1072": name}, LABELS, frame_votes(), EMPTY)[1]
    v["grounded_name_id"][3] = 8
    assert not associate(v, CLASSES, LABELS, frame_votes(), EMPTY)[1]


def test_smooth_depth_is_distinct_from_occlusion():
    v = points()
    contacts = np.array([[g, g, 1, 2, 7, 0] for g in range(3)])
    assert associate(v, CLASSES, LABELS, EMPTY, contacts, mode="surface")[1]
    # Many adjacent pixels in one camera group still count as one.
    contacts[:, 0] = 0
    events = associate(v, CLASSES, LABELS, EMPTY, contacts, mode="surface")[1]
    assert events[0]["smooth"] == 1
    contacts[0, 4:] = [0, 8]
    assert not associate(v, CLASSES, LABELS, frame_votes(), contacts)[1]
    with pytest.raises(ValueError):
        observe(LABELS, np.array([[0, 1, 0, 20, 0, 5]]), EMPTY)


def test_split_requires_disjoint_views_and_preserves_unowned_suffix():
    v = points(601)
    v["instance_id"][:600] = 43
    v["instance_id"][600] = 0
    v["x"][:320] = np.arange(320) % 30 * 0.012
    v["x"][320:600] = 1.0 + np.arange(280) % 30 * 0.012
    v["native_source_instance_id"][:320] = 1
    v["native_source_instance_id"][320:600] = 2
    labels, codes, info = component_codes(v, CLASSES, 600)
    assert len(info) == 1
    ids, accepted = split(v, labels, codes, info, frame_votes(True))
    assert np.all(ids[320:600] == 44) and ids[600] == 0 and len(accepted) == 1
    assert not split(v, labels, codes, info, frame_votes())[1]
    assert not split(v, labels, codes, info, frame_votes(True)[:6])[1]


def test_ambiguous_competing_anchors_stay_separate():
    row = {
        "shared": 3,
        "smooth": 0,
        "near": 0.9,
        "inside": 1.0,
        "small": 14,
        "large": 110,
        "color": 8,
        "gap": 0,
        "d10": 0.02,
        "purity": 1.0,
        "ancestry": 1.0,
        "median": 0.03,
        "source": 4,
        "target": 5,
        "score": 6.0,
    }
    assert not resolve([row, {**row, "target": 6, "score": 6.3}], set())
    assert resolve([row, {**row, "source": 3, "score": 5.0}], {(3, 4)}) == [row]
