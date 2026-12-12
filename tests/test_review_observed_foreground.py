import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from review_observed_foreground import review


def make_setup():
    shape = (13, 13)
    xyz_type = [(axis, "f4") for axis in "xyz"]
    cloud = np.zeros(4, dtype=xyz_type + [("semantic_id", "i4"), ("instance_id", "u4")])
    cloud["z"] = [1, 1, 1, 1.06]
    cloud["semantic_id"] = [418, 418, 418, 19]
    cloud["instance_id"] = [3000000017, 3000000017, 3000000017, 880]
    grid = np.full(shape, -1, "i4")
    grid[6, 5:8] = [0, 3, 1]
    grid[7, 6] = 2
    rgb = np.full((*shape, 3), 93, "u1")
    depth = np.ones(shape, "f4")
    k = np.array([[8, 0, 6], [0, 8, 6], [0, 0, 1]], float)
    views = []
    for offset in (-0.2, 0.2):
        pose = np.eye(4)
        pose[0, 3] = offset
        views.append(
            {
                "pose": pose,
                "K": k,
                "body": np.zeros(shape, bool),
                "support": np.ones(shape, bool),
                "depth_m": depth.copy(),
            }
        )
    return cloud, grid, rgb, depth, np.eye(4), k, 3, views


def test_measured_ray_inherits_open_label_without_replacing_xyz():
    inputs = make_setup()
    old = inputs[0].copy()
    inputs[-1][0]["depth_m"][:] = 0
    changed = review(*inputs)
    assert changed["semantic_id"].tolist() == [418]
    assert changed["instance_id"].tolist() == [3000000017]
    assert changed["live_depth_m"].tolist() == [1.0]
    assert changed["source_vertex"].tolist() == [3]
    assert np.array_equal(old, inputs[0])


def test_abstain_on_correlated_cameras_or_contradictory_measurement():
    inputs = make_setup()
    left, right = inputs[-1]
    left["pose"][0, 3] = 0.19
    assert not len(review(*inputs)["pixel_x"])
    left["pose"][0, 3] = -0.2
    left["body"][:] = True
    assert not len(review(*inputs)["pixel_x"])
    left["body"][:] = False
    left["depth_m"][:] = right["depth_m"][:] = 0
    assert not len(review(*inputs)["pixel_x"])


def test_repeated_splats_and_invalid_target_depth_cannot_supply_evidence():
    inputs = make_setup()
    grid = inputs[1]
    grid[(grid >= 0) & (grid < 3)] = 0
    assert not len(review(*inputs)["pixel_x"])
    inputs = make_setup()
    inputs[3][6, 6] = 0
    assert not len(review(*inputs)["pixel_x"])
    inputs = make_setup()
    inputs[2][6, 6] = 0
    assert not len(review(*inputs)["pixel_x"])
