import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import drape_observations as drapes
import run_open_map_fusion as fusion
from rgbd_view_cache import FrameCache, RegisteredFrames, create, digest


class Camera:
    k = np.eye(3)
    color_valid = np.ones((2, 3), bool)
    calls = 0

    def depth(self, frame):
        self.calls += 1
        return np.full((2, 3), frame, "u2")

    def color(self, frame):
        return np.full((2, 3, 3), frame, "u1")

    def align_mask(self, labels, scores):
        return labels[:, ::-1], scores[:, ::-1]


def frame_source(tmp_path):
    d = tmp_path / "frames"
    d.mkdir()
    file = d / "000003.npz"
    local = np.array([[-1, 0, 128000], [4, 5, 6]], "i4")
    np.savez(
        file,
        local_instance=local,
        semantic=np.arange(6).reshape(2, 3),
        confidence=np.arange(6, dtype="f4").reshape(2, 3) / 6,
    )
    ledger = tmp_path / "FRAMES.json"
    ledger.write_text(json.dumps([{"frame_id": 3, "mask_sha256": digest(file)}]))
    return Camera(), ledger, tmp_path / "cache"


def test_view_cache_keeps_sensor_alignment_and_sparse_ids(tmp_path):
    cam, ledger, root = frame_source(tmp_path)
    result = create(root, cam, ledger, [3], sensor_sha256="A", max_bytes=4096)
    frames = FrameCache(root, sensor_sha256="A", ledger_sha256=digest(ledger))
    assert cam.calls == 1
    with pytest.raises(ValueError, match="budget"):
        frames.preload([3], max_bytes=5)
    hot = frames.preload([3], max_bytes=result["bytes"])
    with pytest.raises(ValueError):
        hot.read(3)["color"][0] = 2
    stream = RegisteredFrames(cam, hot)
    assert np.all(stream.depth(3) == 3) and np.all(stream.color(3) == 3)
    assert np.array_equal(stream.k, cam.k)
    masks = stream.load_masks(3)
    assert masks["local_instance"][0].tolist() == [128000, 0, -1]
    labels, scores = stream.align_mask(masks["semantic"], masks["confidence"])
    assert labels[0].tolist() == [2, 1, 0] and scores[0, 2] == 0 and cam.calls == 1
    with pytest.raises(ValueError, match="different"):
        FrameCache(root, sensor_sha256="stale", ledger_sha256=digest(ledger))
    (root / "3.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid cached"):
        frames.read(3)


def test_failed_frame_is_never_published(tmp_path):
    cam, ledger, root = frame_source(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        create(root, cam, ledger, [3], sensor_sha256="A", max_bytes=10)
    assert not root.exists()
    with pytest.raises(ValueError, match="ordered"):
        create(root, cam, ledger, [3, 3], sensor_sha256="A", max_bytes=4096)
    (tmp_path / "frames/000003.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source mask"):
        create(root, cam, ledger, [3], sensor_sha256="A", max_bytes=4096)
    assert not root.exists()


def test_drape_trim_protected_and_negative_votes(monkeypatch):
    n = 64
    reg = np.zeros((n, 3))
    reg[:, 0] = np.arange(n) * 0.002
    rgb = np.tile([40, 140, 95], (n, 1)).astype("u1")
    rgb[:10] = [210, 225, 220]
    w = np.full(n, 14)
    w[:5] = 8
    owners = np.full(n, 23)
    owners[:5] = 3
    pos = np.ones(n)
    neg = np.zeros(n)
    neg[3] = 1
    guided = np.zeros(n)
    guided[4] = 1
    monkeypatch.setattr(drapes, "continuous_backdrop", lambda *args: (args[4], []))

    def call():
        return drapes.propose(
            reg, [(0, n, {})], rgb, w, owners, guided, 8, 14, pos, neg
        )

    assert len(call()[0]) == 0
    rgb[:10] = [42, 146, 100]
    where, ids = call()
    assert where.tolist() == [0, 1, 2] and ids.tolist() == [23] * 3
    assert np.all(w[:5] == 8)


def test_joint_fusion_redirects_surface_and_preserves_open_terms(monkeypatch):
    v = np.zeros(
        5,
        dtype=[
            (k, "i4")
            for k in (
                "instance_id",
                "semantic_id",
                "grounded_name_id",
                "display_semantic_id",
            )
        ],
    )
    v["semantic_id"] = [2, 2, 5, 6, 5]
    v["instance_id"] = [12, 13, 0, 94, 0]
    v["display_semantic_id"] = v["semantic_id"]
    classes = {"2": "folding easel", "5": "wall", "6": "custom soft case"}

    def resolve(*args, **kwargs):
        return np.array([13, 13, 0, 94, 0]), [{"word": 2, "source": 12, "target": 13}]

    monkeypatch.setattr(fusion, "associate", resolve)

    def call(j=2, owner=12):
        patch = {
            "index": np.array([j]),
            "instance_id": np.array([owner]),
            "semantic_id": np.array([2]),
            "old": np.array([5]),
        }
        return fusion.fuse(v, classes, 4, None, [], None, None, [], {}, {}, [], patch)

    with pytest.raises(ValueError, match="background"):
        call(4)
    with pytest.raises(ValueError, match="existing owner"):
        call(owner=94)
    v["grounded_name_id"][2] = 5
    with pytest.raises(ValueError, match="protected"):
        call()
    v["grounded_name_id"][2] = 0
    assert call()["changed"] == 2
    assert v["instance_id"].tolist() == [13, 13, 13, 94, 0]
    assert v["semantic_id"].tolist() == [2, 2, 2, 6, 5]
    assert np.array_equal(v["semantic_id"], v["display_semantic_id"])
