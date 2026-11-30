import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import render_observed_camera as render


def shifted(dx):
    pose = np.eye(4)
    pose[0, 3] = dx
    return pose


def test_metric_visibility_and_branch_partition():
    depth = np.full((7, 7), 1000, "u2")
    depth[:, :2] = 0
    k = np.array([[100.0, 0, 3], [0, 100.0, 3], [0, 0, 1.0]])
    pts = np.array([[0, 0, 2.0], [1, 0, 1.0], [1, 0, 2.0]])
    branches = [(0, 1, {7: shifted(0)}), (1, 3, {7: shifted(1)})]
    idx, error = render.raster(pts, branches, 7, k, depth)
    assert idx[3, 3] == 1 and error[3, 3] == 0
    assert (idx[:, :2] == -1).all() and idx[0, 6] == -1
    assert (render.raster(pts, branches, 8, k, depth)[0] == -1).all()


def test_reference_selection_deduplicates_and_excludes_query():
    poses = {
        0: shifted(0),
        1: shifted(0.03),
        2: shifted(0.031),
        3: shifted(0.08),
        4: shifted(1.0),
    }
    assert render.references(0, poses, poses) == [1, 3]


class Camera:
    shape = (9, 9)
    k = np.array([[1.0, 0, 4], [0, 1.0, 4], [0, 0, 1.0]])
    offsets = range(6)
    color_valid = np.ones((9, 9), bool)

    def align_mask(self, sem, conf):
        return sem, conf

    def color(self, fid):
        return np.zeros((*self.shape, 3), "u1")

    def depth(self, fid):
        return np.full(self.shape, 1000, "u2")


def test_window_voting_uses_independent_rgbd_observations(tmp_path):
    masks = tmp_path / "frames"
    masks.mkdir()
    rows = []
    for fid in [0, 1, 2, 3]:
        f = masks / f"{fid:06d}.npz"
        np.savez(
            f, semantic=np.full((9, 9), 12, "i2"), confidence=np.ones((9, 9), "f4")
        )
        rows.append({"frame_id": fid, "mask_sha256": render.digest(f)})
    (tmp_path / "FRAMES.json").write_text(json.dumps(rows))
    poses = {0: shifted(0), 1: shifted(0.04), 2: shifted(0.041), 3: shifted(0.1)}
    points = np.tile([0.0, 0.0, 1.0], (4, 1))
    owner = np.full((9, 9), -1)
    owner[0, :4] = np.arange(4)
    static = np.full((9, 9), -1)
    static[0, :4] = [32, 8, 14, 16]
    query = np.zeros((9, 9, 3), "u1")
    labels = {8: "door", 9: "window", 14: "curtain", 16: "shower curtain", 32: "box"}

    def vote(cam, rgb, p):
        return render.window_evidence(
            points,
            [(0, 4, p), (4, 4, {})],
            0,
            cam,
            rgb,
            owner,
            static,
            labels,
            tmp_path,
            {12: "window"},
        )

    repaired, yes, _, report = vote(Camera(), query, poses)
    assert repaired[0, :5].tolist() == [9, 8, 14, 16, -1] and yes[0, 0] == 2
    assert set(report["mask_sha256_by_frame"]) == {1, 3}
    assert np.array_equal(
        vote(Camera(), query, {k: v for k, v in poses.items() if k != 3})[0], static
    )
    assert np.array_equal(vote(Camera(), query + 230, poses)[0], static)
    cam = Camera()
    cam.depth = lambda frame: np.full((9, 9), 3000, "u2")
    assert np.array_equal(vote(cam, query, poses)[0], static)


def test_production_package_and_registered_color(tmp_path):
    import struct
    import zlib

    from plyfile import PlyData, PlyElement

    scene = tmp_path / "room"
    obs = scene / "observations"
    obs.mkdir(parents=True)
    (scene / "classes.json").write_text(json.dumps({"0": "unknown", "9": "window"}))
    posefile = obs / "primary_trajectory.json"
    posefile.write_text(
        json.dumps(
            {
                "matrix_convention": "T_world_camera_m",
                "poses": [
                    {
                        "frame_id": 0,
                        "valid": True,
                        "T_world_camera_m": np.eye(4).tolist(),
                    }
                ],
            }
        )
    )
    ply = np.zeros(
        1,
        dtype=[(c, "f4") for c in ("x", "y", "z")]
        + [("semantic_id", "i4"), ("instance_id", "i4")],
    )
    ply["z"] = 1
    ply["semantic_id"] = 9
    ply["instance_id"] = 73
    PlyData([PlyElement.describe(ply, "vertex")]).write(scene / "map_labeled.ply")
    k = np.eye(4, dtype="<f4")
    k[0, 2] = k[1, 2] = 2
    kc = k.copy()
    kc[0, 2] = 1
    color = np.full((5, 5, 3), 80, "u1").tobytes()
    depth = zlib.compress(np.full((5, 5), 1000, "<u2").tobytes())
    sensor = scene / "room.sens"
    with sensor.open("wb") as fh:
        fh.write(struct.pack("<IQ", 4, 0))
        fh.write(
            np.stack([kc, np.eye(4, dtype="<f4"), k, np.eye(4, dtype="<f4")]).tobytes()
        )
        fh.write(struct.pack("<iiIIIIfQ", 0, 1, 5, 5, 5, 5, 1000.0, 1))
        fh.write(bytes(80) + struct.pack("<QQ", len(color), len(depth)) + color + depth)
    (scene / "result.json").write_text(
        json.dumps(
            {
                "primary_vertices": 1,
                "inputs": {
                    "sensor": render.digest(sensor),
                    "primary_trajectory": render.digest(posefile),
                },
            }
        )
    )
    args = render.parser().parse_args(
        ["--scene", str(scene), "--frame", "0", "--output", str(tmp_path / "out")]
    )
    receipt = render.run(args)
    assert receipt["rgb_registration"] == "calibrated_to_depth"
    assert not receipt["view_conditioned"] and not receipt["secondary_pose_valid"]
    with np.load(tmp_path / "out/camera_labels.npz") as z:
        assert np.array_equal(z["static"], z["view_conditioned"])
        assert z["static_instance_id"][2, 2] == 73
        assert (z["static"][~z["coverage"]] == -1).all()
        assert not np.any(z["rgb_coverage"][:, 0])
    assert (
        render.digest(tmp_path / "out/camera_comparison.png")
        == receipt["output_sha256"]["image"]
    )
    posefile.unlink()
    args = render.parser().parse_args(
        ["--scene", str(scene), "--frame", "0", "--output", str(tmp_path / "no_pose")]
    )
    empty = render.run(args)
    assert empty["pose_status"] == "no matched pose"
    assert empty["vertices_without_primary_pose_source"] == 1
    assert empty["covered_pixels"] == 0
