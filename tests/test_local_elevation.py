import numpy as np
import pytest
from pose_pipeline.scene_graph import build_graph, query_graph
from pose_pipeline.scene_query import execute_query
from pose_pipeline.patch_gravity import consensus_up

def test_offset_height_is_queryable_without_claiming_vertical_support():
    low = np.asarray([[x, y, z] for x in [0., .2] for y in [0., .2] for z in [0., .1]])
    high = low + [.35, .05, .8]
    ids = np.repeat([1, 2], len(low))
    graph = build_graph(np.vstack((low, high)), ids, ids, {'0': 'unknown', '1': 'table', '2': 'box'}, world_up=[0,0,1])
    def ids_for(rel,ref):return query_graph(graph,relation=rel,reference_id=ref)['instance_ids']
    assert ids_for('above',1)==[] and ids_for('supported_by',1)==[]
    assert ids_for('higher_than',1)==[2] and ids_for('lower_than',2)==[1]
    for q in ('find boxes higher than #1', '比实例#1更高的纸箱'):
        assert execute_query(graph,question=q)['instance_ids']==[2]
    for n in graph['nodes']:n.pop('gravity_aligned_bounds_m')
    assert ids_for('higher_than',1)==[2]
    graph['world_up']=None
    assert query_graph(graph,relation='higher_than',reference_id=1)['reason']=='world_up_required'

def test_one_wrongly_labeled_tilted_floor_cannot_provide_gravity():
    rng=np.random.default_rng(3)
    xy=rng.uniform(-4,4,(30000,2))
    floor=np.c_[xy[:,0], xy[:,1], .20 * xy[:,0]]
    wall=np.c_[xy[:,0], np.full(len(xy),4.), xy[:,1]]
    cameras=np.tile(np.eye(4),(6,1,1));cameras[:,2,3]=1.5
    cameras[:,:3,:3]=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    labels=np.repeat([1,2],len(xy))
    up,evidence=consensus_up(np.vstack((floor,wall)),labels,{'1':'floor','2':'wall'},cameras,{'source':'unresolved'})
    assert up is None and evidence['source']=='unresolved'

