import json

import numpy as np
import pytest

from pose_pipeline.graph_regions import attach, overlay
from pose_pipeline.scene_graph import build_graph, query_graph
from pose_pipeline.scene_query import execute_query


def test_observation_endpoints_keep_map_instance_namespace(tmp_path):
    archive = tmp_path / "regions.npz"
    semantic = np.array([1, 1, 0, 0])
    instance = np.array([5, 5, 0, 0])
    metadata = dict(schema="revemap.graph_observation_regions.v1", map_sha256="map",
                    regions=[dict(region_id=1, term="carton", frames=[2, 7],
                                  occupied_cells=8, mean_mask_score=.8)])
    np.savez(archive, index=[2, 3], region_id=[1, 1], metadata=json.dumps(metadata))
    classes = {"0": "unknown", "1": "shelf"}
    sem, ids, vocab, records = overlay(archive, semantic, instance, classes, "map")
    graph = attach(build_graph([[0, 0, 0], [0, .1, 0], [.1, 0, 0], [.1, .1, 0]], sem, ids, vocab), records, 2)
    result = query_graph(graph, label="carton", relation="near", reference_id=5)
    assert result["instance_ids"] == [] and result["endpoint_ids"] == [6] and result["region_ids"] == [1]
    assert graph["unassigned_instance_points"] == 2 and graph["graph_region_points"] == 2
    assert result["objects"][0]["map_instance_id"] is None
    assert list(instance) == [5, 5, 0, 0]
    answer = execute_query(graph, plan={"operation": "count", "label": "carton",
                           "conditions": [{"relation": "near", "reference": {"instance_id": 5}}]})
    assert answer["count"] == 1 and answer["instance_ids"] == [] and answer["region_ids"] == [1]
    with pytest.raises(ValueError, match="different map"):
        overlay(archive, semantic, instance, classes, "other")
    with pytest.raises(ValueError, match="unassigned"):
        overlay(archive, semantic, np.ones(4, dtype=int), classes, "map")
