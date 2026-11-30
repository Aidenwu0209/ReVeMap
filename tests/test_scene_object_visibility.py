from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import guard_scene_objects as guard


def test_glass_ray_can_veto_a_new_box_without_painting_glass_or_blocking_a_nearer_surface(
    tmp_path, monkeypatch
):
    shapes = (40, 80)
    cam_k = np.array([[40.0, 0, 40], [0, 40, 20], [0, 0, 1]])

    class Camera:
        shape = shapes
        k = cam_k

        def __init__(self, unused):
            pass

        def close(self):
            pass

        def depth(self, frame):
            return np.full(self.shape, 1000, "u2")

        def color(self, frame):
            return np.zeros((*self.shape, 3), "u1")

        def align_mask(self, label, confidence):
            return label, confidence

    monkeypatch.setattr(guard, "AlignedSensor", Camera)
    monkeypatch.setattr(guard, "estimated_poses", lambda path: ({5: np.eye(4)}, None))
    mask = np.ones(shapes, "i2")
    mask[13:28, 36:45] = 2
    (tmp_path / "frames").mkdir()
    file = tmp_path / "frames/000005.npz"
    np.savez_compressed(file, semantic=mask, confidence=np.ones(shapes, "f4"))
    frame = dict(frame_id=5, mask_sha256=guard.digest(file))
    monkeypatch.setattr(guard, "mask_rows", lambda *args: [frame])
    dtype = (
        [(k, "f4") for k in "xyz"]
        + [(k, "u1") for k in ("red", "green", "blue")]
        + [("semantic_id", "i4")]
    )
    points = np.zeros(3, dtype)
    points["z"] = [2, 2, 0.5]
    points["x"] = [0, 0.6, 0]
    points["semantic_id"] = 1
    overlay = dict(
        index=np.arange(3),
        label_id=np.full(3, 3),
        instance_id=np.full(3, 7),
        object_id=np.zeros(3),
    )
    classes = {1: "wall", 2: "window", 3: "box"}
    new, stats = guard.check_scene_objects(
        points,
        points,
        points["semantic_id"],
        classes,
        overlay,
        classes,
        tmp_path,
        None,
        "sens",
        "trajectory",
        None,
        None,
    )
    assert new["index"].tolist() == [1, 2] and new["label_id"].tolist() == [3, 3]
    assert stats["aperture_points"] == 1


def test_prior_concrete_object_requires_independent_color_and_majority():
    result = guard.veto_evidence(
        np.array([0, 0, 0, 0, 1], bool),
        np.array([2, 1, 2, 2, 0]),
        np.array([1, 1, 0, 1, 0]),
        np.array([3, 1, 2, 5, 0]),
    )
    assert result.tolist() == [True, False, False, False, True]
