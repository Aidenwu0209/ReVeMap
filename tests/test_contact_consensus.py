import json
import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement
from pose_pipeline.contracts import sha256_file
from pose_pipeline.scene_graph import build_graph, query_graph

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from contact_consensus import endpoint_halo, refine_support
from run_contact_consensus import run


def test_lookup_never_overrides_real_objects():
    x = np.column_stack([np.arange(6) * 0.007, np.zeros((6, 2))])
    ids = np.array([1, 1, 0, 1, 1, 1])
    j, k = endpoint_halo(x, ids)
    assert j.tolist() == [2] and k.tolist() == [1] and ids[2] == 0
    ids[0] = 2
    assert not len(endpoint_halo(x, ids)[0])
    with pytest.raises(ValueError):
        endpoint_halo(x, ids, limit=0.2)


def sample():
    lower = np.array([(i * 0.03, j * 0.03, 0.0) for i in range(10) for j in range(10)])
    upper = np.array(
        [
            (i * 0.03, j * 0.03, k * 0.04 + 0.025)
            for i in range(4)
            for j in range(4)
            for k in range(5)
        ]
    )
    p = np.vstack([lower, lower + [0.005, 0.005, 0.005], upper])
    i = np.repeat([1, 2, 3], [len(lower), len(lower), len(upper)])
    s = np.where(i == 3, 2, 1)
    cl = {"0": "unknown", "1": "design bench", "2": "model"}
    g = build_graph(p, s, i, cl, world_up=[0, 0, 1])
    g["edges"] = [e for e in g["edges"] if e["relation"] == "near"]
    g["edges"].append(
        {"source": 3, "target": 1, "relation": "supported_by", "symmetric": False}
    )
    return g, p, i, s, cl


def test_witnessed_contact_and_reverse_path_veto():
    g, p, i, _, _ = sample()
    result = refine_support(g, p, i)
    assert query_graph(result, relation="supported_by", reference_id=2)[
        "instance_ids"
    ] == [3]
    assert query_graph(g, relation="supported_by", reference_id=2)["instance_ids"] == []
    g["edges"].append(
        {"source": 2, "target": 3, "relation": "above", "symmetric": False}
    )
    assert refine_support(g, p, i) == g


def test_publish_and_bind_receipts(tmp_path):
    g, p, i, s, cl = sample()
    vertices = np.rec.fromarrays(
        [*p.T, s.astype("i4"), i.astype("i4")], names="x,y,z,semantic_id,instance_id"
    )
    m = tmp_path / "cloud.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(m)
    c = tmp_path / "labels.json"
    c.write_text(json.dumps(cl))
    g["provenance"] = {"map_sha256": sha256_file(m), "classes_sha256": sha256_file(c)}
    graph = tmp_path / "input.json"
    graph.write_text(json.dumps(g))
    result = run(graph, m, c, tmp_path / "new")
    assert result["new_edges"] == 2
    assert sha256_file(m) == g["provenance"]["map_sha256"]
    c.write_text("{}")
    with pytest.raises(ValueError):
        run(graph, m, c, tmp_path / "other")
