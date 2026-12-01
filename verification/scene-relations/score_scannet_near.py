"""Seal native graph edges before scoring distances on an independent reference mesh."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from pose_pipeline.contracts import sha256_file
from pose_pipeline.scene_graph import build_graph


def read(p):
    return json.loads(p.read_bytes())


def arrays(folder):
    v = PlyData.read(folder/'map_labeled.ply')['vertex'].data
    return np.column_stack([v[k] for k in 'xyz']), v['semantic_id'], v['instance_id']


def seal(args):
    rows = [r for r in read(args.native/'PLAN.json')['rows'] if r['dataset']=='ScanNet' and r['split']=='val']
    families = {}
    for r in sorted(rows,key=lambda r:r['scene']):
        families.setdefault(r['family'],r['scene'])
    cohort = sorted(families.values(), key=lambda s:hashlib.sha256(('physical-near:'+s).encode()).hexdigest())[:35]
    output = {}
    for scene in cohort:
        folder=args.delivery/scene
        xyz,sem,ids=arrays(folder)
        classes=read(folder/'classes.json')
        sha=sha256_file(folder/'map_labeled.ply')
        assert read(folder/'result.json')['outputs']['map_labeled.ply']==sha
        pairsets={}
        for method in ('boxes','measured'):
            graph=build_graph(xyz,sem,ids,classes,relation_policy=method)
            pairsets[method]=sorted([r['source'],r['target']] for r in graph['edges'] if r['relation']=='near')
        output[scene]=dict(map_sha256=sha,pairs=pairsets)
    with (args.output/'sealed.json').open('x') as f: json.dump(output,f)


def match_objects(pred, instance, valid):
    a,b=pred[valid],instance[valid]
    pairs,counts=np.unique(np.column_stack((a,b)),axis=0,return_counts=True)
    aid,ac=np.unique(a,return_counts=True);bid,bc=np.unique(b,return_counts=True)
    a_sizes,b_sizes=dict(zip(aid,ac)),dict(zip(bid,bc))
    matches={}
    for (i,j),intersection in zip(pairs,counts):
        if i>0 and j>0 and intersection/(a_sizes[i]+b_sizes[j]-intersection)>.5:
            assert j not in matches and i not in matches.values()
            matches[int(j)]=int(i)
    return matches


def score(args):
    sealed=read(args.output/'sealed.json')
    rows=[];counts_by_scene=[]
    for scene,record in sealed.items():
        folder=args.delivery/scene
        assert sha256_file(folder/'map_labeled.ply')==record['map_sha256']
        xyz,_,ids=arrays(folder)
        with np.load(args.cache/(scene+'.npz'),allow_pickle=False) as z:
            gt,sem,obj,transform=[z[k] for k in ('gx','gs','gi','transform')]
        xyz=xyz @ transform[:3,:3].T+transform[:3,3]
        d,index=cKDTree(xyz).query(gt)
        valid=sem<20
        # Walls, floor and void cannot take a foreground object's matching ID.
        things=(sem>=2)&(sem<20)&(obj>0)
        matches=match_objects(np.where(d<=.05,ids[index],0),np.where(things,obj,0),valid)
        objects={int(i): gt[things&(obj==i)] for i in np.unique(obj[things])}
        trees={i:cKDTree(p) for i,p in objects.items()}
        boxes={i:(p.min(axis=0),p.max(axis=0)) for i,p in objects.items()}
        edges={k:{tuple(sorted(pair)) for pair in pairs} for k,pairs in record['pairs'].items()}
        counts_by_scene.append({'scene':scene,'reference_objects':len(objects),'matched_objects':len(matches),
                                'map_sha256':record['map_sha256']})
        for a,b in combinations(sorted(objects),2):
            al,ah=boxes[a];bl,bh=boxes[b]
            lower=np.linalg.norm(np.maximum(0.,np.maximum(al-bh,bl-ah)))
            if lower>.60:
                truth=False; provenance='disjoint_reference_bounds'
            else:
                first,second=sorted((a,b),key=lambda i:len(objects[i]))
                distances=trees[second].query(objects[first],distance_upper_bound=.601)[0]
                if (distances<=.40).sum()>=3:
                    truth=True;provenance='three_reference_vertices_within_40cm'
                elif distances.min()>.60:
                    truth=False;provenance='surfaces_over_60cm_despite_close_bounds'
                else:
                    continue
            matched=a in matches and b in matches
            predictions={m: matched and tuple(sorted((matches[a],matches[b]))) in e for m,e in edges.items()}
            rows.append(dict(scene=scene,a=a,b=b,truth=truth,matched=matched,reference=provenance,**predictions))
    for filename,data in [('pairs.csv',rows),('overlap.csv',counts_by_scene)]:
        with (args.output/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    from collections import Counter
    scores={}
    for method in ('boxes','measured'):
        scores[method]={}
        for group,filtered in [('all',rows),('matched',[r for r in rows if r['matched']]),
                               ('hard_negatives',[r for r in rows if r['matched'] and r['reference']=='surfaces_over_60cm_despite_close_bounds'])]:
            scores[method][group]=dict(Counter('tp' if r[method] and r['truth'] else 'fp' if r[method] else
                'fn' if r['truth'] else 'tn' if r['matched'] else 'unresolved_negative' for r in filtered))
    result=dict(scenes=len(sealed),matched_objects=sum(v['matched_objects'] for v in counts_by_scene),
                reference_objects=sum(v['reference_objects'] for v in counts_by_scene),scores=scores,
                prediction_sha256=sha256_file(args.output/'sealed.json'))
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('seal','score'))
    p.add_argument('delivery',type=Path)
    p.add_argument('native',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    opt=p.parse_args()
    opt.output.mkdir(parents=True,exist_ok=True)
    (seal if opt.stage=='seal' else score)(opt)
