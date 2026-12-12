import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import registered_mask_association as association


def make_points():
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    fields += [(k, "u1") for k in ("red", "green", "blue")]
    fields += [
        (k, "i4")
        for k in (
            "semantic_id",
            "instance_id",
            "native_source_instance_id",
            "grounded_name_id",
        )
    ]
    points = np.zeros(43, dtype=fields)
    points["semantic_id"] = 92
    points["instance_id"][:20] = 97
    points["instance_id"][20:42] = 96
    points["x"][:20] = np.arange(20) / 100
    points["x"][20:42] = np.arange(22) / 100
    points["z"] = 1
    return points


def observations():
    return np.array(
        [
            [0, 10, 92, 97, 97, 1, 13],
            [0, 10, 92, 96, 96, 1, 15],
            [1, 30, 92, 97, 97, 7, 10],
            [1, 30, 92, 96, 96, 7, 18],
        ]
    )


def test_group_votes_and_separation_override():
    points = make_points()
    classes = {"92": "oscillating fan"}
    rows = observations()
    original = points.copy()
    ids, events = association.associate(points, classes, rows, [])
    assert np.all(ids[:42] == 96) and ids[42] == 0
    assert len(events) == 1 and events[0]["groups"] == 2
    assert np.array_equal(points, original)
    rows[2:, 0] = 0
    assert not association.associate(points, classes, rows, [])[1]
    assert not association.associate(points, classes, observations(), [[97, 96, 1]])[1]
    separated = observations()
    separated[-1, 5] = 8
    assert not association.associate(points, classes, separated, [])[1]


@pytest.mark.parametrize("name", ["keyboard", "desk", "laptop", "table", "display"])
def test_protected_owner_and_open_name(name):
    points = make_points()
    points["semantic_id"][0] = 91
    classes = {"91": name, "92": "hanging light"}
    assert not association.associate(points, classes, observations(), [])[1]
    ids, _ = association.associate(
        points, classes, observations(), [], protect_devices=False
    )
    assert ids[0] == 97 and ids[1] == 96
    points["grounded_name_id"][0] = 1
    assert not association.associate(
        points, classes, observations(), [], protect_devices=False
    )[1]


def test_registered_camera_rejects_depth_and_pixel_duplicates():
    class Camera:
        k = np.diag([100.0, 100.0, 1.0])
        shape = (1, 22)
        color_valid = np.ones(shape, bool)

        def depth(self, _):
            depth = np.full(self.shape, 1000)
            depth[0, 3] = 300
            return depth

        def color(self, _):
            return np.zeros((*self.shape, 3), dtype=np.uint8)

        def align_mask(self, terms, scores):
            return np.roll(terms, 1, axis=1), np.roll(scores, 1, axis=1)

    vertices = make_points()
    xyz = np.column_stack([vertices[k] for k in "xyz"])
    xyz[0] = xyz[1]
    camera = Camera()
    raw = np.ones(camera.shape, dtype=np.int32)
    raw[0, -1] = 0

    def masks(_):
        return {"semantic": raw, "local_instance": raw, "confidence": raw.astype("f4")}

    rows = association.capture_counts(
        vertices,
        vertices["instance_id"],
        {"92": "portable fan"},
        {"1": "portable fan"},
        xyz,
        [(0, len(vertices), {7: np.eye(4)})],
        camera,
        [7],
        masks,
    )
    assert rows.tolist() == [[0, 7, 92, 96, 96, 1, 20], [0, 7, 92, 97, 97, 1, 18]]
