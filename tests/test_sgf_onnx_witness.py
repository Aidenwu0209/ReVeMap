"""Graph input and message direction tests for the optional CPU witness."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sgf_onnx_witness as sgf


def test_open_nodes_keep_ids_and_both_edge_directions():
    rng = np.random.default_rng(42)
    dtype = [(c, "f8") for c in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")]
    dtype += [("instance_id", "i4"), ("semantic_id", "i4")]
    vertices = np.zeros(720, dtype)
    for i, (id_, category, center) in enumerate(
        [(13, 1, 0), (27, 2, 0.18), (39, 3, 4.0)]
    ):
        v = vertices[i * 240 : (i + 1) * 240]
        xyz = rng.uniform(-0.08, 0.08, size=(len(v), 3))
        xyz[:, 0] += center
        for j, axis in enumerate("xyz"):
            v[axis] = xyz[:, j]
        v["red"], v["green"], v["blue"] = 255, 127, 0
        v["instance_id"], v["semantic_id"] = id_, category
    before = vertices.copy()
    f, desc, edges, records, _ = sgf.extract_segments(
        vertices,
        {"1": "music workstation", "2": "table", "3": "shelf"},
        [[0.0, 0.0, 2.0]],
        [0, 0, 1],
    )
    np.testing.assert_array_equal(vertices, before)
    assert [row["id"] for row in records] == [13, 27, 39]
    assert records[0]["open_name"] == "music workstation"
    assert {tuple(p) for p in edges} == {(0, 1), (1, 0)}
    assert f.shape == (3, 9, 512) and desc.shape == (3, 11)
    np.testing.assert_allclose(np.linalg.norm(f[:, :3, :], axis=1).max(1), 1, atol=1e-6)
    np.testing.assert_allclose(f[:, 3, :], 1)
    np.testing.assert_allclose(f[:, 5, :], -1)
    np.testing.assert_allclose(np.linalg.norm(f[:, 6:, :], axis=1), 1, atol=1e-6)


def test_floor_fit_uses_camera_sign_and_handles_missing_floor():
    rng = np.random.default_rng(17)
    xy = rng.normal(size=(400, 2))
    points = np.column_stack((xy, 0.2 * xy[:, 0] - 0.4 * xy[:, 1]))
    expected = sgf.unit(np.array([-0.2, 0.4, 1.0]))
    basis, n = sgf.gravity_basis(points, [0.0, 0.0, 1.0])
    assert n == 400
    np.testing.assert_allclose(basis[:, 2], expected, atol=1e-6)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-6)
    assert np.linalg.det(basis) > 0.999
    fallback, n = sgf.gravity_basis(points[:0], [0, -1, 0])
    assert n == 0
    np.testing.assert_array_equal(fallback[:, 2], [0, -1, 0])
    with pytest.raises(ValueError):
        sgf.gravity_basis(points, [0, 0, 0])


def test_raw_directed_features_and_normalized_outputs():
    witness = sgf.AuthorNetwork.__new__(sgf.AuthorNetwork)
    witness.labels = ["a", "b"]
    witness.predicates = ["same part", "none"]
    observed = []

    def operation(name, values, outputs):
        n = len(values[0])
        if name == "obj_pnetenc":
            return [np.zeros((n, 504), dtype="f4")]
        if name == "rel_pnetenc":
            observed.append(values[0][:, :, 0].copy())
            return [np.zeros((n, 256), dtype="f4")]
        if name.endswith("MultiHeadedEdgeAttention"):
            return [np.zeros((n, 256), dtype="f4"), np.zeros((n, 256), dtype="f4")]
        if name.endswith("prop"):
            return [np.zeros((n, 512), dtype="f4")]
        return [np.log(np.tile([0.2, 0.8], (n, 1)))]

    witness.compute = operation
    d = np.ones((3, 11), dtype="f4")
    d[0] = 2
    e = np.array([[0, 1], [1, 0]], dtype="i8")
    node, edge = witness.predict(np.zeros((3, 9, 512), dtype="f4"), d, e)
    np.testing.assert_allclose(observed[0][0], -observed[0][1])
    np.testing.assert_allclose(observed[0][0, :6], np.ones(6))
    np.testing.assert_allclose(observed[0][0, 6:], np.full(5, np.log(2.0)))
    np.testing.assert_allclose(node, np.tile([0.2, 0.8], (3, 1)))
    np.testing.assert_allclose(edge, np.tile([0.2, 0.8], (2, 1)))


def test_registered_trajectory_and_camera_centers(tmp_path):
    a, b = tmp_path / "primary.json", tmp_path / "secondary.json"
    pose = np.eye(4)
    pose[:3, 3] = [2, 3, 5]
    a.write_text(
        json.dumps({"poses": [{"T_world_camera_m": pose.flatten().tolist()}]}),
        encoding="utf-8",
    )
    b.write_text(
        json.dumps({"centers_m": [[11, 13, 17]], "up": [0, -1, 0]}), encoding="utf-8"
    )
    centers, up = sgf.camera_geometry([a, b])
    np.testing.assert_array_equal(centers, [[2, 3, 5], [11, 13, 17]])
    np.testing.assert_array_equal(up, [0, -1, 0])
    a.write_text(json.dumps({"poses": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="No registered camera"):
        sgf.camera_geometry([a])
