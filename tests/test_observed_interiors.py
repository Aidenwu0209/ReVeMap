from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from complete_observed_interiors import (
    depth_interiors,
    empty_source_points,
    neighbor_proposals,
)

LABELS = {
    "0": "unlabeled",
    "1": "wall",
    "2": "box",
    "3": "curtain",
    "4": "otherfurniture",
}


def make_points(labels, ids):
    fields = [(key, "f4") for key in "xyz"] + [
        (key, "u1") for key in ("red", "green", "blue")
    ]
    data = np.zeros(
        len(labels), dtype=fields + [("semantic_id", "i4"), ("instance_id", "i4")]
    )
    data["semantic_id"], data["instance_id"] = labels, ids
    data["x"] = np.linspace(0, 0.04, len(labels))
    return data


def test_only_truly_unnamed_native_and_public_vertices_can_be_filled():
    native = make_points([0, 0, 0, 2, 0], [0, 4, 0, 0, 0])
    result = empty_source_points(
        np.arange(6),
        native,
        np.array([0, 0, 2, 0, 0, 0]),
        np.array([0, 0, 0, 0, 3, 0]),
        LABELS,
        LABELS,
    )
    assert result.tolist() == [True, False, False, False, False, False]


def test_query_needs_same_instance_and_protects_established_concrete_or_aperture_labels():
    native = make_points([2, 2, 0, 3, 2, 1], [8, 8, 0, 0, 0, 0])
    labels = np.array([2, 2, 0, 0, 1, 1])
    idx, anchors = neighbor_proposals(
        native, native, labels, native["instance_id"], LABELS, LABELS, {"box"}
    )
    assert idx.tolist() == [2, 4]
    assert set(anchors.ravel()) == {0, 1}
    ids = native["instance_id"].copy()
    ids[0] = 99
    assert not len(
        neighbor_proposals(native, native, labels, ids, LABELS, LABELS, {"box"})[0]
    )


def test_depth_discontinuity_and_hole_exclude_surface_side_of_boundary():
    depth = np.full((7, 9), 1000, "u2")
    depth[:, 5:] = 1600
    depth[2, 2] = 0
    interior = depth_interiors(depth).reshape(depth.shape)
    assert not interior[:, 4:6].any()
    assert not interior[2, 2] and not interior[3, 2]
    assert interior[4, 2] and interior[4, 7]
