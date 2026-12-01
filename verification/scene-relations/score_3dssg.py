"""Compare fixed box/centroid geometry with independent 3DSSG labels."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from pose_pipeline.scene_graph import relation_edges


def read(path):
    return json.loads(path.read_bytes())


def triples(edges):
    return {(r['source'], r['target'], r['relation']) for r in edges}


def truth(rows, nodes):
    positive, negative = set(), set()
    for source, target, _, kind in rows:
        a, b = int(source), int(target)
        if a == b or min(a, b) <= 0:
            continue
        if kind == 'close by':
            positive.add((min(a,b), max(a,b), 'near'))
        if kind in ('standing on', 'lying on', 'supported by'):
            positive.add((a,b,'supported_by'))
            positive.add((a,b,'above'))
        if kind in ('higher than','lower than'):
            positive.add((a,b,'above') if kind == 'higher than' else (b,a,'above'))
    for a,b,relation in positive:
        if relation != 'near':
            negative.add((b,a,relation))
    # A certified lower bound on surface spacing from reference-instance geometry.
    # Unlisted but closer pairs remain unknown.
    for a,b in combinations(nodes,2):
        low1,high1=np.array(a['aabb_min_m']),np.array(a['aabb_max_m'])
        low2,high2=np.array(b['aabb_min_m']),np.array(b['aabb_max_m'])
        if np.linalg.norm(np.maximum(0,np.maximum(low1-high2,low2-high1))) > .75:
            i,j=sorted((a['instance_id'],b['instance_id']))
            negative.add((i,j,'near'))
    return positive, negative - positive


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('split',choices=['development','confirmation'])
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    raw=read(args.archive/'relationships.json')
    gt={s['scan']:s['relationships'] for s in raw['scans']}
    all_ids=[s['reference_scene'] for s in read(args.archive/'SELECTION.json')['scenes']]
    ordered=sorted(set(all_ids),key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    assert len(ordered)==len(all_ids)==47
    chosen=ordered[:12] if args.split=='development' else ordered[12:]
    rows=[]
    for scene in chosen:
        graph=read(args.archive/'inference'/scene/'GEOMETRY.json')
        assert graph['world_up']==[0,0,1] and not graph['provenance']['GT_relations_used']
        nodes=graph['nodes']
        pos,neg=truth(gt[scene],nodes)
        bounds={n['instance_id']:tuple(np.array(n[key]) for key in ('aabb_min_m','aabb_max_m','centroid_m')) for n in nodes}
        ref=triples(graph['edges'])
        for method in ('boxes','measured'):
            pred=triples(relation_edges(nodes,bounds,{},.5,.05,.25,1_000_000,method))
            if method=='boxes': assert pred==ref,(scene,sorted(pred^ref)[:4])
            for kind in ('near','above','supported_by'):
                p={e for e in pred if e[2]==kind}
                t={e for e in pos if e[2]==kind}
                n={e for e in neg if e[2]==kind}
                rows.append(dict(scene=scene,method=method,relation=kind,positive=len(t),negative=len(n),
                                 tp=len(p&t),fn=len(t-p),fp=len(p&n),tn=len(n-p),
                                 unlisted=len(p-t-n),all_predicted=len(p)))
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'per-scene.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    counts=defaultdict(Counter)
    for row in rows:
        counts[row['method']+'/'+row['relation']].update({k:v for k,v in row.items() if type(v) is int})
    result=dict(scenes=chosen,results=counts,reference_sha256=hashlib.sha256((args.archive/'relationships.json').read_bytes()).hexdigest())
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(counts))


if __name__=='__main__':
    main()
