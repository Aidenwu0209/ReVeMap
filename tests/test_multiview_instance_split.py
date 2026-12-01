from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import split_observed_instances as split


@pytest.mark.parametrize(
    "same_mask,displacement,same_parent,expected",
    [
        (True, 0.12, True, 1),
        (False, 0.12, True, 2),
        (True, 0.01, True, 2),
        (True, 0.12, False, 2),
    ],
)
def test_one_mask_and_separate_viewpoints_preserve_identity(
    monkeypatch, tmp_path, same_mask, displacement, same_parent, expected
):
    camera = SimpleNamespace(depth=lambda f: np.zeros((1, 12)))
    poses = {0: np.eye(4), 10: np.eye(4)}
    poses[10][0, 3] = displacement
    xyz = np.column_stack([np.arange(12), np.zeros(12), np.zeros(12)])
    monkeypatch.setattr(
        split,
        "observed_pixels",
        lambda rows, *args: (np.arange(len(rows)), rows[:, 0].astype(int)),
    )
    mask = np.ones(12, "u1")
    masks = (
        [mask]
        if same_mask
        else [np.where(np.arange(12) < 6, 1, 0), np.where(np.arange(12) >= 6, 1, 0)]
    )
    monkeypatch.setattr(
        split,
        "matching_masks",
        lambda *args: [(("bicycle", "bike"), (0.9, 0.9), m) for m in masks],
    )
    children = [
        dict(
            instance_id=i,
            parent_instance_id=1 if same_parent else i + 5,
            term="bicycle",
            paired_terms=["bicycle", "bike"],
            frames=[0, 10],
            vertices=6,
            parent_vertices=100,
            separation={},
        )
        for i in (2, 3)
    ]
    patch = {"index": np.arange(12), "instance_id": np.repeat([2, 3], 6)}
    ledger = {"frames": [{"frame_id": i, "file": str(i)} for i in poses]}
    result = split.join_cowitnessed_fragments(
        patch, children, xyz, [(0, 12, poses)], camera, tmp_path, ledger
    )
    assert len(result) == expected
    assert len(np.unique(patch["instance_id"])) == expected


def test_coplanar_colored_regions_do_not_become_new_instances():
    x, y = np.meshgrid(np.arange(31) * 0.01, np.arange(31) * 0.01)
    pts = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    child = (
        (pts[:, 0] > 0.1) & (pts[:, 0] < 0.2) & (pts[:, 1] > 0.1) & (pts[:, 1] < 0.2)
    )
    assert split.separation_evidence(pts[child], pts[~child]) is None
    raised = pts[child].copy()
    raised[:, 2] += 0.13
    assert split.separation_evidence(raised, pts[~child]) is not None


def test_sparse_patch_reverses_all_display_fields_and_checks_input():
    v = np.zeros(
        3,
        dtype=[
            ("instance_id", "i4"),
            ("semantic_id", "u1"),
            ("display_semantic_id", "u1"),
            ("x", "f4"),
        ],
    )
    v["x"] = np.arange(3)
    v["display_semantic_id"][1] = 3
    p = dict(
        index=np.array([1]),
        instance_id=np.array([19]),
        semantic_id=np.array([31]),
        parent_instance_id=np.array([0]),
        previous_semantic_id=np.array([0]),
        previous_display_semantic_id=np.array([3]),
    )
    new = split.apply_split(v, p)
    np.testing.assert_array_equal(new["x"], v["x"])
    np.testing.assert_array_equal(split.apply_split(new, p, reverse=True), v)
    with pytest.raises(ValueError):
        split.apply_split(new, p)
    with pytest.raises(OverflowError):
        split.apply_split(v, {**p, "semantic_id": np.array([800])})
