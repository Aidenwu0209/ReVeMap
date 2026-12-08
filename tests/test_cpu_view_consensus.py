import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import view_consensus as policy


def test_anchor_counts_distinct_image_pixels_with_sparse_owners():
    vertices = np.arange(24)
    ids = np.full(24, 920000001, dtype="i4")
    words = np.full(24, 7, dtype="i4")
    assert (
        policy.owner_code(vertices, np.repeat([4, 6], 12), words, ids, (7,), 17) == -1
    )
    tag = policy.owner_code(vertices, np.arange(24), words, ids, (7,), 17)
    assert tag == 920000001 * 17 + 7


def test_local_geometry_needs_visible_neighbors_of_the_candidate():
    xyz = np.zeros((7, 3), "f4")
    rgb = np.zeros((7, 3), "u1")
    points = np.array([0])
    tags = np.array([1, 2, 2, 2, 1, 1, 1])
    assert not policy.geometry_agrees(xyz, rgb, tags, points, np.array([2]))[0]
    tags[4:] = 2
    assert policy.geometry_agrees(xyz, rgb, tags, points, np.array([2]))[0]
    assert not policy.geometry_agrees(
        xyz[:1], rgb[:1], tags[:1], points, np.array([2])
    )[0]


def test_camera_copies_do_not_replace_viewpoint_diversity(monkeypatch):
    dtype = [(k, "i4") for k in ["semantic_id", "instance_id", "red", "green", "blue"]]
    v = np.zeros(24, dtype=dtype)
    v["semantic_id"] = 1
    v["instance_id"] = 920000001
    v["instance_id"][0] = 0
    xyz = np.zeros((24, 3), "f4")

    class Camera:
        shape = (4, 6)

        def __init__(self, path):
            pass

        def depth(self, frame):
            return np.zeros(self.shape, "u2")

        def color(self, frame):
            return np.zeros((*self.shape, 3), "u1")

        def close(self):
            pass

    monkeypatch.setattr(policy, "AlignedSensor", Camera)
    monkeypatch.setattr(policy, "visible", lambda *args: (np.arange(24), np.arange(24)))
    monkeypatch.setattr(
        policy,
        "matching_masks",
        lambda *args: iter([(("laptop", "notebook"), 1, np.ones(24, bool))] * 3),
    )
    vocab = {"0": "unknown", "1": "laptop", "2": "notebook"}
    banks = {f: [(None, {"frame_id": f})] for f in (0, 10, 20)}

    def run(offsets, workers):
        poses = {f: np.eye(4, dtype="f4") for f in banks}
        for p, offset in zip(poses.values(), offsets, strict=True):
            p[0, 3] = offset
        return policy.infer(
            v,
            xyz,
            xyz,
            [(0, 24, poses)],
            vocab,
            {"0": "unknown"},
            None,
            None,
            [],
            banks,
            [],
            workers=workers,
        )

    m, strict, _ = run([0.0, 0.0, 0.0], 2)
    assert m[0].tolist() == [0] and not len(strict[0])
    a = run([0.0, 0.1, 0.2], 1)
    b = run([0.0, 0.1, 0.2], 2)
    for candidate in [a, b]:
        assert candidate[1][0].tolist() == [0]
        assert candidate[1][1].tolist() == [920000001 * 3 + 1]
