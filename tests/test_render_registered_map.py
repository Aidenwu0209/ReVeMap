import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import render_registered_map as render


@pytest.fixture
def scene(tmp_path):
    src = tmp_path / "map_labeled.ply"
    cloud = np.zeros(
        3,
        dtype=[(k, "f4") for k in "xyz"]
        + [("semantic_id", "i4"), ("instance_id", "u4")],
    )
    cloud["z"] = 1
    cloud["x"] = [0, 1, 2]
    cloud["semantic_id"] = [2, 418, 418]
    cloud["instance_id"] = [8, 3000000017, 3000000017]
    PlyData([PlyElement.describe(cloud, "vertex")]).write(src)
    (tmp_path / "classes.json").write_text(
        json.dumps({"2": "shelf", "418": "copper-colored test probe"}), encoding="utf8"
    )
    original = np.eye(4)
    corrected = original.copy()
    corrected[0, 3] = -2
    camera = {"primary": original.tolist(), "tracked": corrected.tolist()}
    cal = {
        "K": [[2, 0, 1], [0, 2, 2], [0, 0, 1]],
        "map_sha": render.digest(src),
        "shape": [5, 13],
        "ranges": [[0, 1, "primary"], [1, 3, "instrument"]],
        "submaps": {
            "instrument": {
                "recorded": "primary",
                "corrected": "tracked",
                "on_missing": "recorded",
            }
        },
        "frames": {"12": camera},
    }
    return src, tmp_path, cal


def draw(scene, recorded_only=False):
    src, folder, cal = scene
    (folder / "cameras.json").write_text(json.dumps(cal))
    out = folder / "result.npz"
    render.run(src, folder, 12, out, recorded_only=recorded_only)
    with np.load(out, allow_pickle=False) as data:
        return dict(data)


def test_submap_projection_preserves_open_ids_and_falls_back(scene):
    new = draw(scene)
    grid = new["vertex_index"]
    assert grid[2, [1, 7, 9]].tolist() == [0, 1, 2]
    assert new["semantic_id"][2, 7] == 418
    assert new["instance_id"][2, 7] == 3000000017
    assert new["instance_id"][0, 0] == -1
    assert json.loads(str(new["classes_json"]))["418"] == "copper-colored test probe"
    assert new["registered_pose_used"] and not new["depth_available"]
    recorded = draw(scene, recorded_only=True)
    assert recorded["vertex_index"][2, [1, 3, 5]].tolist() == [0, 1, 2]
    assert not recorded["registered_pose_used"]
    del scene[2]["frames"]["12"]["tracked"]
    fallback = draw(scene)
    for key in ("vertex_index", "semantic_id", "instance_id"):
        assert np.array_equal(fallback[key], recorded[key])
    assert not fallback["registered_pose_used"]
    cal = scene[2]
    cal["submaps"]["instrument"]["on_missing"] = "skip"
    omitted = draw(scene)
    assert set(np.unique(omitted["vertex_index"])) == {-1, 0}
    assert omitted["vertices_skipped_without_pose"] == 2
    cal["frames"]["12"]["reference_raster_sha"] = str(omitted["vertex_index_sha256"])
    draw(scene)
    cal["frames"]["12"]["reference_raster_sha"] = "0" * 64
    with pytest.raises(ValueError, match="stored reference"):
        draw(scene)


def test_measured_depth_and_reference_seals(scene):
    _, folder, cal = scene
    (folder / "frames").mkdir()
    depth = np.zeros((5, 13), dtype="u2")
    depth[2, 7] = 2000
    np.savez(folder / "frames/12.npz", depth_mm=depth)
    data = draw(scene)
    assert data["depth_available"] and data["vertex_index"][2, 7] == -1
    assert data["vertex_index"][2, 9] == 2
    cam = cal["frames"]["12"]
    cam["reference_raster_sha"] = hashlib.sha256(
        data["vertex_index"].tobytes()
    ).hexdigest()
    assert str(draw(scene)["vertex_index_sha256"]) == cam["reference_raster_sha"]
    cam["reference_raster_sha"] = "0" * 64
    with pytest.raises(ValueError, match="stored reference"):
        draw(scene)
    del cam["reference_raster_sha"]
    cal["ranges"][1][0] = 2
    with pytest.raises(ValueError, match="partition"):
        draw(scene)
    cal["map_sha"] = "0" * 64
    with pytest.raises(ValueError, match="PLY SHA256"):
        draw(scene)
