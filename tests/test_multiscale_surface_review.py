"""Conservative recovery of unowned background inside measured open objects."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from multiscale_surface_review import propose


@pytest.fixture
def scene():
    xyz = (np.indices((5, 5, 5)).reshape(3, -1).T - 2) * 0.04
    n = len(xyz)
    fields = [(k, "f8") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    fields += [(k, "i4") for k in ("instance_id", "semantic_id", "grounded_name_id")]
    p = np.zeros(n, fields)
    for k, row in zip("xyz", xyz.T):
        p[k] = row
    p["instance_id"] = 38
    p["semantic_id"] = 404
    p["semantic_id"][[0, 62]] = 1
    p["instance_id"][[0, 62]] = -1
    vocab = {"1": "wall", "404": "projection lens housing", "508": "camera shoe"}
    grid = {"inverse": np.arange(n), "xyz": xyz, "plane": np.zeros(n, bool)}
    masks = {
        "pairs": np.array([[62, 38, 404]]),
        "votes": np.array([1]),
        "seen": np.array([1]),
    }
    fresh = {"votes": np.ones(n), "share": np.full(n, 0.8), "term": np.full(n, 404)}
    return p, vocab, grid, masks, fresh


def test_uses_existing_open_name_and_owner_without_mutation(scene):
    original = scene[0].copy()
    assert propose(*scene).tolist() == [[62, 38, 404]]
    np.testing.assert_array_equal(scene[0], original)


@pytest.mark.parametrize(
    "reason",
    [
        "plane",
        "named",
        "owned",
        "novel",
        "lost",
        "different",
        "split",
        "weak",
        "bad_owner",
        "budget",
        "flat",
        "adjacent",
    ],
)
def test_does_not_claim_weak_or_contested_surface(scene, reason):
    p, _, grid, masks, fresh = scene
    if reason == "plane":
        grid["plane"][62] = True
    if reason == "named":
        p["grounded_name_id"][62] = 42
    if reason == "owned":
        p["instance_id"][62] = 314
    if reason == "novel":
        p["semantic_id"][62] = 508
    if reason == "lost":
        p["semantic_id"][0] = 404
    if reason == "different":
        fresh["term"][62] = 508
    if reason == "split":
        masks["seen"][0] = 2
    if reason == "weak":
        fresh["share"][62] = 0.5
    if reason == "bad_owner":
        masks["pairs"][0, 1] = 9
    if reason == "budget":
        masks["pairs"] = np.array([[62, 38, 404], [0, 38, 404]])
        masks["seen"] = masks["votes"] = np.array([1, 1])
    if reason == "flat":
        p["z"] = 0
    if reason == "adjacent":
        p["instance_id"][63] = 314
    assert propose(*scene).shape == (0, 3)


def test_grid_alignment(scene):
    scene[2]["inverse"] = scene[2]["inverse"][:-1]
    with pytest.raises(ValueError, match="grid"):
        propose(*scene)


def test_bad_camera_count(scene):
    scene[3]["seen"][0] = 0
    with pytest.raises(ValueError, match="camera"):
        propose(*scene)


def test_cli_rejects_overlapping_frames_and_writes_only_patch(scene, tmp_path):
    import json

    from plyfile import PlyData, PlyElement
    from run_multiscale_surface_review import digest, run

    p, classes, grid, masks, fresh = scene
    source = tmp_path / "map.ply"
    PlyData([PlyElement.describe(p, "vertex")]).write(source)
    original_hash = digest(source)
    (tmp_path / "classes.json").write_text(json.dumps(classes))
    np.savez(tmp_path / "geometry.npz", inverse=grid["inverse"], xyz=grid["xyz"])
    np.savez(
        tmp_path / "anchors.npz", wall_plane=grid["plane"], floor_plane=grid["plane"]
    )
    np.savez(tmp_path / "masks.npz", **masks)
    np.savez(tmp_path / "fresh.npz", **fresh)
    cfg = {f.stem: {"path": f.name, "sha256": digest(f)} for f in tmp_path.iterdir()}
    cfg.update(frames=[3, 4], fresh_frames=[4, 5])
    manifest = tmp_path / "input.json"
    out = tmp_path / "out"
    manifest.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="share frames"):
        run(manifest, out)
    assert not out.exists()
    cfg["fresh_frames"] = [5]
    manifest.write_text(json.dumps(cfg))
    report = run(manifest, out)
    assert digest(source) == original_hash == report["map_sha256"]
    assert report["changed"] == 1
    assert digest(out / "changes.npz") == report["patch_sha256"]
    with np.load(out / "changes.npz", allow_pickle=False) as z:
        assert {k: z[k].tolist() for k in z.files} == {
            "index": [62],
            "semantic_id": [404],
            "instance_id": [38],
            "old": [1],
        }
    with pytest.raises(FileExistsError):
        run(manifest, out)


def test_capture_counts_repeated_frames_at_one_location_once():
    from multiscale_surface_review import capture

    class Camera:
        k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]])
        color_valid = np.ones((8, 64), bool)

        def depth(self, frame):
            return np.full((8, 64), 1000, "u2")

        def color(self, frame):
            return np.zeros((8, 64, 3), "u1")

        def align_mask(self, labels, confidence):
            return labels, confidence

    def load(_):
        mask = np.ones((8, 64), "i4")
        return {
            "local_instance": mask,
            "semantic": mask,
            "confidence": mask.astype("f4"),
        }

    fields = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    fields += [(k, "i4") for k in ("semantic_id", "instance_id", "grounded_name_id")]
    p = np.zeros(22, fields)
    p["x"] = np.arange(-10, 12) * 0.01
    p["z"] = 1
    p["semantic_id"][:20] = 37
    p["instance_id"][:20] = 51
    p["semantic_id"][-2:] = 406
    p["grounded_name_id"][-1] = 3
    xyz = np.column_stack([p[k] for k in "xyz"])
    classes = {"37": "industrial light", "406": "wall"}
    poses = {i: np.eye(4) for i in range(3)}
    poses[2][0, 3] = 0.13
    masks = capture(
        p,
        classes,
        {"1": "industrial light"},
        xyz,
        [(0, len(p), poses)],
        Camera(),
        [0, 1, 2],
        load,
    )
    assert masks["pairs"].tolist() == [[20, 51, 37]]
    assert masks["votes"].tolist() == masks["seen"].tolist() == [2]
