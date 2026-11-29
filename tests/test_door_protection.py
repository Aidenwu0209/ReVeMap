import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from door_identity import local_existing, new_panel
from door_spatial import close_holes, filter_restore
from retain_witnessed_doors import select_crops


def test_repeated_boxes_do_not_count_as_separate_camera_frames():
    def view(frame, label):
        return {
            "valid": True,
            "executed": True,
            "sam_class_id": 8,
            "candidate_instance_id": 3,
            "projected_instance_share": 0.9,
            "visible_points": 100,
            "label": label,
            "frame_id": frame,
        }

    records = {"instance_id": 3, "evidence": [view(i, "room door") for i in (0, 0, 20)]}
    assert select_crops(records, 8) is None
    records["evidence"].append(view(30, "cabinet door"))
    assert select_crops(records, 8) is None
    records["evidence"].append(view(40, "bifold door"))
    assert select_crops(records, 8)[:2] == (3, 0.75)


def test_enclosed_hole_and_exterior_share_the_plane():
    y, z = np.mgrid[-0.2:0.201:0.02, -0.2:0.201:0.02]
    kept = y**2 + z**2 > 0.05**2
    ring = np.column_stack([y[kept] * 0, y[kept], z[kept]])
    assert close_holes(np.array([[0, 0, 0], [0, 0.24, 0]]), ring).tolist() == [
        True,
        False,
    ]


def test_erased_panel_requires_support_at_refined_coordinates():
    y, z = np.mgrid[:16, :16] * 0.009
    n = y.size
    a = np.zeros(
        n,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("semantic_id", "u1"),
            ("instance_id", "i4"),
        ],
    )
    a["y"], a["z"], a["semantic_id"], a["instance_id"] = y.ravel(), z.ravel(), 8, 3
    b = a.copy()
    b["x"][0] = 0.4
    b["semantic_id"] = 1
    classes = {"1": "wall", "8": "door"}
    ids = np.arange(n)
    ix, tags, log = filter_restore(
        a,
        b,
        classes,
        classes,
        b["semantic_id"],
        b["instance_id"],
        ids,
        np.full(n, 31),
        [{"native_id": 3, "output_id": 31}],
    )
    assert np.array_equal(ix, ids[1:])
    assert np.all(tags == 31)
    assert log[0]["mode"] == "lost_panel"


def test_new_instance_requires_a_coherent_surface_in_the_depth_observations():
    y, z = np.mgrid[0:0.9:0.04, 0:1.8:0.04]
    points = np.column_stack([y.ravel() * 0, y.ravel(), z.ravel()])
    obs = {"frames": 10, "positive_share": 0.85, "height_width_m": [1.8, 0.9]}
    direct = np.ones(len(points), bool)
    up = np.array([0.0, 0.0, 1.0])
    assert new_panel(points, direct, len(points), up, obs)[0]
    # Crops that saw only the lower edge do not support creating the entire door.
    assert not new_panel(points, points[:, 2] < 0.7, len(points), up, obs)[0]


def test_existing_door_id_follows_local_anchors_only():
    points = np.column_stack([np.arange(40) / 400, np.zeros((40, 2))])
    target = np.vstack([points, points + [1, 0, 0]])
    ids = np.repeat(19, len(points))
    winner, supported = local_existing(target, points, ids)
    assert winner == 19
    assert supported[:40].all() and not supported[40:].any()
    ids[:20] = 18
    assert local_existing(target, points, ids)[0] == 0
