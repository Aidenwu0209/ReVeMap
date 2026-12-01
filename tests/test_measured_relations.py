import json

import numpy as np
import pytest

from pose_pipeline.observed_scene import floor_up, observed_evidence
from pose_pipeline.scene_graph import build_graph
from pose_pipeline.contracts import sha256_file


def test_proximity_needs_several_real_surface_cells():
    # Identical bounds overlap along x/y although the two diagonal lines stay apart.
    line = np.linspace(0, 2, 150)
    xyz = np.vstack((np.column_stack((line, line, 0*line)),
                     np.column_stack((line, line + .9, 0*line))))
    ids = np.repeat([1, 2], len(line))
    args = (xyz, ids, ids, {'0':'unknown','1':'desk','2':'bed'})
    assert any(e['relation']=='near' for e in build_graph(*args, relation_policy='boxes')['edges'])
    assert all(e['relation']!='near' for e in build_graph(*args)['edges'])


def test_floor_plane_and_pose_evidence_can_abstain():
    grid = np.linspace(-1, 1, 24)
    xyz = np.array([[x, -.8, z] for x in grid for z in grid])
    camera = np.eye(4)
    camera[1,3] = -2
    poses = [{'T_world_camera_m':camera.tolist()} for _ in range(3)]
    args = (xyz, np.full(len(xyz), 5), {'5':'floor'})
    up, audit = floor_up(*args, poses)
    np.testing.assert_allclose(up, [0,-1,0], atol=1e-8)
    assert audit['camera_above_share']==1
    assert floor_up(*args, poses[:1])[0] is None
    camera[1,3]=0
    assert floor_up(*args, [{'T_world_camera_m':camera.tolist()}]*3)[0] is None


def test_grounded_names_are_bound_to_the_refined_instance(tmp_path):
    data = np.array([(9,2),(9,2),(9,0),(7,0)], dtype=[('instance_id','i4'),('grounded_name_id','i4')])
    files={'map_labeled.ply':b'example','classes.json':b'{}',
           'grounded_names.json':json.dumps([dict(id=2, native_instance_id=7, term='printer',
                                                 witnesses=[dict(frame_id=6),dict(frame_id=17)])]).encode()}
    for name,payload in files.items(): (tmp_path/name).write_bytes(payload)
    receipt={'outputs':{k:sha256_file(tmp_path/k) for k in files}}
    _,_,names,_=observed_evidence(tmp_path,receipt,data,None,{},[0,0,1])
    assert names==[dict(instance_id=9,vlm_name='printer',support_frames=[6,17])]
    (tmp_path/'grounded_names.json').write_bytes(b'[]')
    with pytest.raises(ValueError,match='digest mismatch'):
        observed_evidence(tmp_path,receipt,data,None,{},[0,0,1])
    (tmp_path/'grounded_names.json').unlink()
    receipt['outputs']['observations/primary_trajectory.json']='0'*64
    up, gravity, names, _=observed_evidence(tmp_path,receipt,data,None,{},None)
    assert up is None and gravity['missing_file']=='observations/primary_trajectory.json' and names==[]
    poses=tmp_path/'observations'/'primary_trajectory.json'
    poses.parent.mkdir()
    poses.write_bytes(b'{}')
    with pytest.raises(ValueError,match='digest mismatch'):
        observed_evidence(tmp_path,receipt,data,None,{},[0,0,1])


def test_run_sam3_publishes_graph_from_returned_inventory(tmp_path, monkeypatch, capsys):
    import argparse
    from revemap.demo import create_demo
    from pose_pipeline.semantic_runtime import pipeline
    from pose_pipeline.semantic_runtime.__main__ import add_commands
    from pose_pipeline.scene_graph import query_graph

    fixture = tmp_path / "sealed"
    create_demo(fixture)
    directory = tmp_path / "run"
    directory.mkdir()
    monkeypatch.setattr(pipeline, "run", lambda args: {"artifacts": str(fixture / "ARTIFACTS.json")})
    parser = argparse.ArgumentParser()
    add_commands(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["run-sam3", "--manifest", "test", "--runtime", "test", "--output", str(directory)])
    args.handler(args)
    receipt = json.loads(capsys.readouterr().out)
    graph = json.loads((directory / "scene_graph.json").read_bytes())
    assert receipt["scene_graph"] == str(directory / "scene_graph.json")
    assert query_graph(graph, label="cup")["instance_ids"] == [2]
