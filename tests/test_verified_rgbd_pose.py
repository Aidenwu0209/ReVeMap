"""Regression checks for observation-only registration and guarded fusion."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verified_rgbd_pose import (
    VerifiedPose,
    fuse_level_views,
    fuse_registered_views,
    sample_surface,
)


def flat_scene():
    d = np.full((240, 320), 1000, np.uint16)
    rgb = np.full((*d.shape, 3), 70, np.uint8)
    k = np.array([[300, 0, 159], [0, 300, 119], [0, 0, 1]])
    points, _n, u, v, _fold = sample_surface(d, k)
    return VerifiedPose(points, rgb[v, u]), d, rgb, k


def test_plane_corrected_without_mutating_map_or_camera():
    reg, d, rgb, k = flat_scene()
    pose = np.eye(4)
    pose[2, 3] = 0.021
    out, r = reg.refine(d, rgb, k, pose)
    assert r["accepted"]
    assert abs(out[2, 3]) < 0.001
    assert r["after_mm"] < r["before_mm"]
    assert pose[2, 3] == 0.021
    assert np.all(reg.tree.data[:, 2] == 1)


@pytest.mark.parametrize(
    "delta,reason", [(0, "weak_gain"), (0.05, "drift"), (0.2, "few_matches")]
)
def test_original_returned_on_weak_or_large_motion(delta, reason):
    reg, d, rgb, k = flat_scene()
    pose = np.eye(4)
    pose[2, 3] = delta
    out, r = reg.refine(d, rgb, k, pose)
    assert not r["accepted"] and r["reason"] == reason
    np.testing.assert_array_equal(out, pose)
    assert r["before_mm"] == r["after_mm"]


def test_missing_depth_does_not_invent_correspondences():
    reg, d, rgb, k = flat_scene()
    out, r = reg.refine(np.zeros_like(d), rgb, k, np.eye(4))
    assert not r["accepted"] and r["test_count"] == 0
    np.testing.assert_array_equal(out, np.eye(4))


def vertices():
    pts = np.zeros(
        3,
        dtype=[(x, float) for x in "xyz"]
        + [(k, int) for k in ("red", "green", "blue", "instance_id")],
    )
    pts["instance_id"] = [0, 26, 149]
    pts["z"] = 1
    return pts


def test_do_not_replace_positive_owners_or_fill_without_depth():
    a = np.array([[1, 2, -1, -1, 0, -1]])
    b = np.array([[2, 1, 1, 1, 2, 1]])
    d = np.array([[0, 0, 0, 1000, 0, 2000]])
    out = fuse_registered_views(
        a, b, vertices(), np.zeros((*a.shape, 3)), d, np.eye(4), 2, 2
    )
    np.testing.assert_array_equal(out, [[1, 2, -1, 1, 2, -1]])
    np.testing.assert_array_equal(a, [[1, 2, -1, -1, 0, -1]])


def test_only_level_unowned_plane_may_fill():
    a = np.full((10, 10), -1)
    b = np.zeros_like(a)
    d = np.full_like(a, 1000)

    def apply(g):
        return fuse_registered_views(
            a,
            b,
            vertices(),
            np.zeros((*a.shape, 3)),
            d,
            np.eye(4),
            2,
            2,
            intrinsics=np.eye(3),
            gravity=g,
        )

    assert np.all(apply([0, 1, 0]) == -1)
    out = apply([0, 0, 1])
    assert np.all(out[3:7, 3:7] == 0)
    assert np.all(out[:3] == -1)


def test_unknown_vertex_indices_cannot_wrap():
    with pytest.raises(ValueError, match="Out-of-range"):
        fuse_registered_views(
            np.array([[-2]]),
            np.array([[0]]),
            vertices(),
            np.zeros((1, 1, 3)),
            np.array([[1000]]),
            np.eye(4),
            2,
            2,
        )


def test_level_wrapper_estimates_down_axis_from_trajectory():
    a = np.full((10, 10), -1)
    b = np.zeros_like(a)
    d = np.full_like(a, 1000)
    poses = np.repeat(np.eye(4)[None, :, :], 3, axis=0)
    poses[1:, :3, 1:3] = np.array([[0, 0], [0, -1], [1, 0]])
    result = fuse_level_views(
        a,
        b,
        vertices(),
        np.zeros((*a.shape, 3)),
        d,
        np.eye(4),
        2,
        2,
        intrinsics=np.eye(3),
        camera_trajectory=poses,
    )
    assert np.all(result[3:7, 3:7] == 0)
    poses[2, :3, 1:3] *= -1
    with pytest.raises(ValueError, match="No stable vertical axis"):
        fuse_level_views(
            a,
            b,
            vertices(),
            np.zeros((*a.shape, 3)),
            d,
            np.eye(4),
            2,
            2,
            intrinsics=np.eye(3),
            camera_trajectory=poses,
        )
