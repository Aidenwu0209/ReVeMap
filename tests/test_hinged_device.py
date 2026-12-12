import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from device_camera_evidence import confirm_rays, panel_visible
from reconstruct_hinged_device import append_vertices, shift
from run_hinged_device import combine


def test_single_camera_does_not_move_device():
    centers = np.array([[0, 0, 0], [0, 0, 4]])
    changes = np.tile([0.04, 0, 0], (2, 1))
    np.testing.assert_array_equal(shift(np.zeros(3), centers, changes), np.zeros(3))
    centers[1, 2] = 1
    np.testing.assert_allclose(shift(np.zeros(3), centers, changes), changes[0])
    changes[1] *= -1
    np.testing.assert_array_equal(shift(np.zeros(3), centers, changes), np.zeros(3))


def test_visible_only_inside_frontal_view():
    model = {
        "hinge": np.array([0.0, 0.0, 1.0]),
        "up": np.array([0.0, -1.0, 0.0]),
        "normal": np.array([0.0, 0.0, -1.0]),
        "width": 0.33,
        "height": 0.2,
    }
    k = np.array([[120, 0, 50], [0, 120, 50], [0, 0, 1]])
    assert panel_visible(np.eye(4), k, (100, 100), model)
    assert not panel_visible(np.eye(4), k, (100, 52), model)
    model["normal"] *= -1
    assert not panel_visible(np.eye(4), k, (100, 100), model)


def test_rearrange_registered_range_preserves_parents():
    base = np.arange(8)
    extra = np.array([8, 9])
    np.testing.assert_array_equal(
        combine(base, 3, 6, extra), [0, 1, 2, 6, 7, 3, 4, 5, 8, 9]
    )
    with pytest.raises(ValueError):
        combine(base, 3, 10, extra)


def test_query_protects_foreground_grounded_names_and_rival_owners():
    columns = [
        "x",
        "y",
        "z",
        "red",
        "green",
        "blue",
        "instance_id",
        "semantic_id",
        "grounded_name_id",
    ]
    vertices = np.zeros(5, dtype=[(c, "i4") for c in columns])
    vertices["z"] = 2
    vertices["instance_id"] = [0, 0, 0, 8, 12]
    vertices["semantic_id"] = [1, 1, 1, 5, 99]
    vertices["grounded_name_id"][1] = 1
    old = np.array([[0, 1, 2, 3]])
    local = np.full_like(old, 4)
    rgb = np.full((1, 4, 3), 235, "u1")
    depth = np.array([[0.0, 0.0, 1.0, 0.0]])
    result = confirm_rays(
        old, local, vertices, rgb, depth, np.eye(4), 4, 99, 100, 12, {1}
    )
    np.testing.assert_array_equal(result, [[4, 1, 2, 3]])
    np.testing.assert_array_equal(old, [[0, 1, 2, 3]])
    with pytest.raises(ValueError):
        append_vertices({}, vertices, 8, 99, 100)
