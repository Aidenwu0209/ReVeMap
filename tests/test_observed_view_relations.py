import numpy as np
import pytest

from pose_pipeline.near_evidence import annotate_near
from pose_pipeline.scene_graph import build_graph, query_graph
from pose_pipeline.scene_query import execute_query, parse_question
from pose_pipeline.view_relations import add_measured_parts, surface_relations
from pose_pipeline.observed_floor_region import add_observed_floor


def fixture():
    box = np.array(
        [[x, y, z] for x in (0, 0.08, 0.16) for y in (0, 0.08, 0.16) for z in (0, 0.08)]
    )
    xyz = np.vstack([box, box + [0.30, 0, 0.10]])
    ids = np.repeat([3, 5], len(box))
    graph = build_graph(
        xyz, ids, ids, {"0": "unknown", "3": "laptop", "5": "table"}, world_up=[0, 0, 1]
    )
    return graph, xyz, ids


def test_independent_near_and_selective_queries_keep_ordinary_edge():
    graph, xyz, ids = fixture()
    assert (
        execute_query(graph, question="count laptops reliably near #5")["reason"]
        == "observed_graph_required"
    )
    close = [(1, [0, 0, 0], xyz, ids), (2, [0.03, 0, 0], xyz, ids)]
    assert not query_graph(
        surface_relations(graph, close), relation="confirmed_near", reference_id=5
    )["instance_ids"]
    fused = surface_relations(graph, close + [(3, [0.25, 0, 0], xyz, ids)])
    measured = query_graph(fused, relation="confirmed_near", reference_id=5)
    assert measured["instance_ids"] == [3]
    annotate_near(fused, xyz, ids)
    assert query_graph(fused, relation="near", reference_id=5)["instance_ids"] == [3]
    selected = query_graph(fused, relation="selective_near", reference_id=5)[
        "instance_ids"
    ]
    assert (
        execute_query(fused, question="find laptops reliably near #5")["instance_ids"]
        == selected
    )


def test_irregular_shelves_in_selective_near_query():
    _, xyz, ids = fixture()
    owners = np.where(ids == 3, 27, 20)
    graph = build_graph(xyz, owners, owners, {"0": "unknown", "20": "desk", "27": "shelf"})
    graph["selective_near_policy"] = {"threshold": 0.6}
    for edge in graph["edges"]:
        if edge["relation"] == "near":
            edge["selective_near"] = True
    question = "find shelves reliably near #20"
    assert execute_query(graph, question=question)["instance_ids"] == [27]
    assert parse_question("find curves reliably near #20")["label"] == "curves"


def test_open_parts_have_one_owner_and_do_not_increase_physical_ids():
    graph, _, _ = fixture()
    next(node for node in graph["nodes"] if node["instance_id"] == 3)["name"] = (
        "modular controller"
    )
    rows = [
        {
            "owner": 3,
            "part": term,
            "whole": "modular controller",
            "point": [i * 0.02, 0, 0],
            "source_frame": 2,
            "witness_frame": 5,
            "source_center": [0, 0, 0],
            "witness_center": [0.2, 0, 0],
        }
        for term in ("dial", "pressure strip")
        for i in range(10)
    ]
    fused = add_measured_parts(graph, rows + [dict(r, owner=5) for r in rows])
    ans = execute_query(fused, question="find pressure strip part of #3")
    assert not ans["instance_ids"] and len(ans["part_endpoint_ids"]) == 1
    assert ans["count_scope"] == "graph_endpoints_including_observed_parts"
    assert not query_graph(fused, relation="part_of", reference_id=5)["endpoint_ids"]
    parts = query_graph(fused, relation="part_of", reference_id=3)
    assert len(parts["endpoint_ids"]) == 2
    first, second = parts["endpoint_ids"]
    assert execute_query(fused, question="find laptops has part pressure strip")[
        "instance_ids"
    ] == [3]
    assert set(
        query_graph(fused, relation="same_device", reference_id=first)["endpoint_ids"]
    ) == {3, second}
    assert execute_query(fused, question="count objects")["instance_ids"] == [3, 5]
    assert execute_query(fused, question="count objects")["count"] == 2
    assert execute_query(fused, question="count dials")["count"] == 0
    assert len(execute_query(fused, question="#3的部件")["endpoint_ids"]) == 2
    assert (
        len(
            add_measured_parts(
                graph, [dict(r, witness_center=[0.05, 0, 0]) for r in rows]
            )["nodes"]
        )
        == 2
    )
    fused["edges"].append(dict(fused["edges"][-1], target=5))
    with pytest.raises(ValueError, match="owner"):
        query_graph(fused)


def test_unowned_floor_needs_two_poses_and_a_distributed_measured_plane():
    xy = np.array(
        [[x, y, 0] for x in np.arange(0, 2, 0.05) for y in np.arange(0, 2, 0.05)]
    )
    item = np.array(
        [
            [x, y, z]
            for x in np.arange(0.6, 1.1, 0.05)
            for y in np.arange(0.6, 1.1, 0.05)
            for z in np.arange(0.03, 0.45, 0.06)
        ]
    )
    xyz = np.vstack([xy, item])
    ids = np.r_[np.zeros(len(xy), int), np.full(len(item), 9)]
    graph = build_graph(
        xyz,
        np.where(ids == 0, 1, 2),
        ids,
        {"0": "unknown", "1": "floor", "2": "case"},
        world_up=[0, 0, 1],
    )
    frame = (2, [0, 0, 1], xy)
    assert not len(add_observed_floor(graph, xyz, ids, ids == 0, [frame])[1])
    fused, rows, floor = add_observed_floor(
        graph, xyz, ids, ids == 0, [frame, (4, [0.4, 0, 1], xy)]
    )
    assert len(rows) == len(xy)
    assert query_graph(fused, relation="above", reference_id=floor)["instance_ids"] == [
        9
    ]
    assert query_graph(fused, label="floor")["instance_ids"] == []
