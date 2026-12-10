import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import capture_geometry_guard as capture
import review_geometric_additions as guard


@pytest.fixture
def packet(tmp_path, monkeypatch):
    class Source:
        k = np.array([[30.0, 0, 20.0], [0, 30.0, 16.0], [0, 0, 1.0]])
        shape = (32, 40)
        color_offsets = [None] * 5

        def __init__(self, _path):
            pass

        def depth(self, f):
            return np.full(self.shape, 1000 if f else 0, np.uint16)

        def color(self, _f):
            return np.full((*self.shape, 3), 40, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(capture, "AlignedSensor", Source)
    scene = tmp_path / "test.sens"
    scene.write_bytes(b"test camera inputs")
    xyz = np.column_stack((np.linspace(-0.04, 0.04, 21), np.zeros(21), np.ones(21)))
    kind = np.zeros(21, np.uint8)
    kind[-1] = 1
    proposals = tmp_path / "source.npz"
    np.savez(proposals, xyz=xyz, rgb=np.full((21, 3), 40, np.uint8), source_kind=kind)
    primary, secondary = {}, {}
    for f in range(5):
        pose = np.eye(4)
        pose[0, 3] = 0.10 * f
        primary[str(f)] = pose.tolist()
        pose[0, 3] += 0.5
        secondary[str(f)] = pose.tolist()
    metadata = tmp_path / "camera.json"
    frames = list(range(5))
    metadata.write_text(
        json.dumps(
            {
                "tracking_frames": frames,
                "observation_frames": frames,
                "primary": primary,
                "secondary": secondary,
            }
        )
    )
    folder = tmp_path / "packet"
    capture.capture(scene, proposals, metadata, folder)
    return folder


def metadata(packet):
    path = packet / "manifest.json"
    return path, json.loads(path.read_bytes())


def test_real_observations_filter_measured_points_and_keep_other_sources(
    packet, tmp_path
):
    out = tmp_path / "mask.npz"
    info = guard.review(packet, out)
    with np.load(out) as p:
        keep = p["keep"]
    assert keep.tolist() == [False] * 20 + [True]
    assert info["keep_sha256"] == hashlib.sha256(keep.tobytes()).hexdigest()
    with pytest.raises(ValueError, match="preserves"):
        guard.review(packet, packet / "proposals.npz")


def test_independent_pose_support_and_missing_secondary(packet):
    path, meta = metadata(packet)
    meta["frames"][2].update(rgbd_pose=meta["frames"][2]["primary"], rgbd_hops=1)
    path.write_text(json.dumps(meta))
    assert guard.decide(packet)[0].all()
    for f in meta["frames"]:
        f.update(rgbd_pose=None, secondary=None)
    path.write_text(json.dumps(meta))
    assert guard.decide(packet)[0].all()


def test_repeated_or_corrupt_camera_evidence_fails(packet):
    path, meta = metadata(packet)
    meta["frames"].append(meta["frames"][-1])
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="just once"):
        guard.decide(packet)
    meta["frames"].pop()
    meta["frames"][-1]["sha"] = "0" * 64
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="checksum"):
        guard.decide(packet)
