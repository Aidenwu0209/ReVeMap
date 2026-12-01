"""Bind RGB-only interior annotations to the same published map for both graphs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from pose_pipeline.scene_graph import build_from_artifacts, query_graph


def read(path):
    return json.loads(path.read_bytes())


def trace(directory, filename, frame):
    rows = read(directory / 'observations' / (filename + '_trajectory.json'))['poses']
    return np.asarray(next(r for r in rows if r['valid'] and r['frame_id'] == frame)['T_world_camera_m']).reshape(4,4)


def binding(samples, depth, intrinsics, poses, trees, ids):
    h,w = depth.shape
    pixels = set()
    for x,y in samples:
        u,v = int(x*w/460),int(y*h/260)
        pixels.update((i,j) for i in range(max(0,u-3), min(w,u+4)) for j in range(max(0,v-3),min(h,v+4)))
    u,v = np.array(sorted(pixels)).T
    z=depth[v,u]
    use=(z>.18)&(z<10)
    if not use.any(): return dict(id=0,points=0,reason='no_depth')
    u,v,z=u[use],v[use],z[use]
    fx,fy,cx,cy=intrinsics
    camera=np.column_stack(((u-cx)*z/fx,(v-cy)*z/fy,z))
    distances, matches=[],[]
    for pose,tree,instance in zip(poses,trees,ids):
        world=camera @ pose[:3,:3].T+pose[:3,3]
        d,i=tree.query(world)
        distances.append(d)
        matches.append(instance[i])
    best=np.argmin(distances,axis=0)
    distances=np.min(distances,axis=0)
    matched=np.choose(best,matches)
    picks=np.where(distances<.065,matched,0)
    obj,count=np.unique(picks,return_counts=True)
    index=int(count.argmax()); winner=int(obj[index])
    accepted=winner>0 and count[index] >= .55*len(picks) and count[index]>=9
    return dict(id=winner if accepted else 0, points=len(picks), winner_share=float(count[index]/len(picks)),
                hist={str(int(k)):int(n) for k,n in zip(obj,count)},reason='bound' if accepted else 'missing_or_ambiguous')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('annotations',type=Path)
    parser.add_argument('delivery',type=Path)
    parser.add_argument('native',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('split',choices=('development','confirmation'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cases=read(args.annotations)
    rows=[];bindings={}
    for case in cases['frames']:
        if case['split']!=args.split: continue
        key,fr=case['key'].split('_'); frame=int(fr)
        directory,=args.delivery.glob('2026*_'+key+'_*')
        native=args.native/'rooms'/directory.name
        original=Path(read(native/'prepared.json')['manifest'])
        raw=next(v for v in read(original)['frames'] if v['frame_id']==frame)
        depth=cv2.imread(raw['depth_path'],-1).astype('f4')*.001
        receipt=read(directory/'result.json')
        vertex=PlyData.read(directory/'map_labeled.ply')['vertex'].data
        xyz=np.column_stack([vertex[k] for k in 'xyz'])
        cut=receipt['primary_vertices']
        trees=[cKDTree(xyz[:cut]),cKDTree(xyz[cut:])]
        ids=[vertex['instance_id'][:cut],vertex['instance_id'][cut:]]
        poses=[trace(directory,k,frame) for k in ('primary','secondary')]
        bound={key:binding(samples,depth,raw['intrinsics'],poses,trees,ids) for key,samples in case['objects'].items()}
        bindings[case['key']]=dict(objects=bound,source_scene=directory.name,map_sha256=receipt['outputs']['map_labeled.ply'],
                                   color_sha256=hashlib.sha256(Path(raw['color_path']).read_bytes()).hexdigest())
        queries=set()
        for a,b,yes,no in case['pairs']:
            for kind in yes:
                queries.add((a,b,kind,True))
                if kind!='near': queries.add((b,a,kind,False))
            queries.update((a,b,kind,False) for kind in no)
        graph=build_from_artifacts(directory,relation_policy='boxes')
        baseline={**graph,'world_up':None,'edges':[e for e in graph['edges'] if e['relation'] not in ('above','supported_by')]}
        for method,graph in [('original_default',baseline),('boxes',graph),
                             ('measured',build_from_artifacts(directory,relation_policy='measured'))]:
            if method=='measured':
                bindings[case['key']].update(gravity=graph['gravity_evidence'],nodes=len(graph['nodes']),edges=len(graph['edges']))
                (args.output/(case['key']+'-graph.json')).write_text(json.dumps(graph,ensure_ascii=False,allow_nan=False))
            for a,b,kind,truth in sorted(queries):
                x,y=bound[a]['id'],bound[b]['id']
                valid=x>0 and y>0 and x!=y and (kind=='near' or graph['world_up'] is not None)
                hit=bool(valid and x in query_graph(graph,relation=kind,reference_id=y)['instance_ids'])
                rows.append(dict(frame=case['key'],source=a,target=b,relation=kind,truth=truth,method=method,
                                 matched=valid,predicted=hit,outcome='TP' if truth and hit else 'FN' if truth else
                                 'FP' if hit else 'TN' if valid else 'unresolved_negative'))
    with (args.output/'per-query.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (args.output/'bindings.json').write_text(json.dumps(bindings,indent=2)+'\n')
    from collections import Counter
    counts={m:dict(Counter(r['outcome'] for r in rows if r['method']==m)) for m in ('original_default','boxes','measured')}
    print(json.dumps(counts),flush=True)


if __name__=='__main__':
    main()
