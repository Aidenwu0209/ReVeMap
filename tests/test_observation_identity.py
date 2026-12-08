"""Regression checks for local identity evidence and replaying relabeled rooms."""

import hashlib
import json
from pathlib import Path

import pytest


def test_view_hypothesis_needs_distinct_shape_and_matching_surround(monkeypatch):
    import cv2
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from observation_identity import compare_appearance, describe_frame, describe_region

    def region(rgb, shape, frame):
        image = np.full((144, 192, 3), [164, 190, 105], dtype=np.uint8)
        m = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(m, [np.array(shape, dtype=np.int32)], 1)
        image[m.astype(bool)] = rgb
        g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return describe_region(m, describe_frame(g, image, cv2.SIFT_create(), frame))

    s = [[34, 40], [110, 35], [105, 55], [76, 77], [38, 56]]
    a = region([52, 62, 46], s, 0)
    b = region([46, 54, 44], s, 5)
    assert compare_appearance(a, b)[1]["method"] == "short_term_appearance_hypothesis"
    assert compare_appearance(a, region([205, 30, 57], s, 5)) is None
    rect = [[34, 40], [110, 40], [110, 78], [34, 78]]
    assert (
        compare_appearance(region([50, 60, 50], rect, 0), region([50, 60, 50], rect, 5))
        is None
    )


def test_replay_requires_real_unchanged_rgb_and_geometry(tmp_path, monkeypatch):
    import numpy as np
    from plyfile import PlyData, PlyElement

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from build_object_memory import map_context

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    old = tmp_path / "from" / "scene"
    new = tmp_path / "to" / "scene"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    sensor = tmp_path / "capture"
    sensor.write_bytes(b"camera")
    arr = np.array(
        [(0.0, 0.0, 1.0, 51, 26, 15, 1)],
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("instance_id", "<i4"),
        ],
    )

    def write(d):
        f = d / "map_labeled.ply"
        PlyData([PlyElement.describe(arr, "vertex")], text=False).write(f)
        return digest(f)

    orig = write(old)
    (old / "result.json").write_text(
        json.dumps(
            dict(inputs=dict(sensor=digest(sensor)), outputs={"map_labeled.ply": orig})
        )
    )
    q = dict(scene="scene", observed_map_sha256=orig, observation_sha256="f" * 64)
    arr["instance_id"] = 14

    def seal():
        sha = write(new)
        (new / "receipt.json").write_text(
            json.dumps(dict(inputs={"source": orig}, outputs={"map_labeled.ply": sha}))
        )
        return sha

    expected = seal()
    ctx, binding = map_context(q, sensor, new, old)
    assert (
        ctx["observed_map_sha256"] == expected
        and binding["equal_xyz_rgb_vertices"] == 1
    )
    arr["red"] = 60
    seal()
    with pytest.raises(ValueError, match="XYZ/RGB"):
        map_context(q, sensor, new, old)

def test_depth_registration_rejects_nearer_or_partial_surfaces(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from observation_identity import match_measured_regions

    k = np.array([[350, 0, 160], [0, 350, 120], [0, 0, 1]], dtype=float)
    full = np.ones((60, 80), dtype=np.uint8)
    depth = np.full(full.shape, 1600, dtype=np.uint16)
    past = {"mask": full, "frame": {"id": 1, "intrinsics": k, "depth": depth}}
    current = {"mask": full.copy(), "frame": {"id": 4, "intrinsics": k, "depth": depth.copy()}}
    known_pose = {1: None, ("motion", 1): (np.eye(3), np.zeros(3), 20)}
    assert match_measured_regions(past, current, known_pose)[1]["method"] == "registered_rgbd_masks"
    current["frame"]["depth"][:] = 550
    assert match_measured_regions(past, current, known_pose) is None
    current["frame"]["depth"][:] = 1600
    current["mask"][:, 44:] = 0
    assert match_measured_regions(past, current, known_pose) is None


def test_recent_image_clipping_requires_bidirectional_measured_support(monkeypatch):
    import numpy as np
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from observation_identity import match_clipped_regions

    depth = np.full((60, 80), 2000, np.uint16)
    camera = np.array([[320, 0, 160], [0, 320, 120], [0, 0, 1]], float)
    mask = depth.astype(bool)
    mask[:] = False
    mask[15:45, 25:55] = True
    pose = np.eye(4)
    past = dict(mask=mask.astype("u1"), touches_edge=False,
                frame=dict(id=10, epoch=0, depth=depth, pose=pose, intrinsics=camera))
    later = np.zeros_like(mask, dtype="u1")
    later[15:45, :15] = 1
    # A 1 m camera displacement at this range shifts the surface by 40 grid cells.
    new_pose = np.eye(4)
    new_pose[0, 3] = 1
    current = dict(mask=later, touches_edge=True,
                   frame=dict(id=15, epoch=0, depth=depth.copy(), pose=new_pose, intrinsics=camera))
    evidence = match_clipped_regions(past, current)
    assert evidence["source_frame"] == 10
    assert evidence["forward_visible"] < 0.6 and evidence["reverse_visible"] == 1
    current["frame"]["epoch"] = 1
    assert match_clipped_regions(past, current) is None
    current["frame"]["epoch"] = 0
    current["frame"]["depth"][:] = 750
    assert match_clipped_regions(past, current) is None
    current["frame"]["depth"][:] = 2000
    current["mask"][:, 7:] = 0
    assert match_clipped_regions(past, current) is None
