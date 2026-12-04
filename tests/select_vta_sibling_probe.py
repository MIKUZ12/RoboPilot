"""Choose a visible Train fork by endpoint distance and verify the frozen-A oracle."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import sys
from pathlib import Path
import numpy as np
from idm_book_policy import FrozenIDM
from idm_book_data import write_json,VIEWS
from vta_tracks_data import Tracks,cos


def ranked(db):
    groups=defaultdict(list)
    for ep in db.splits['train']['samples']:
        r=db.samples[ep];groups[r['context_id']].append(ep)
    rows=[]
    for ctx,ids in groups.items():
        if len(ids)<2:continue
        task=db.samples[ids[0]]['task_id']
        poses={}
        for ep in ids:
            q,a,_=db.clip('cf',task,ep,0,images=False)
            uv=db.uv(task,q[:,:3])
            if ((uv>=1)&(uv<=126)).all() and np.linalg.norm(a[:,:3].sum(0))>=.5:
                poses[ep]=(q[0],uv,a[:,:3].sum(0))
        for i,j in combinations(poses,2):
            qa,ua,aa=poses[i];qb,ub,ab=poses[j]
            dist=float(np.linalg.norm(ua[-1]-ub[-1]))
            if dist>=40 and np.array_equal(qa,qb) and cos(aa,ab)<=.45:
                rows.append((dist,ctx,task,i,j))
    return sorted(rows,reverse=True)


def main(folder):
    db=Tracks()
    with ThreadPoolExecutor(max_workers=1) as pool:
        rank=pool.submit(ranked,db)
        model=FrozenIDM()
        for dist,ctx,task,i,j in rank.result():
            clips=[db.clip('cf',task,ep,0) for ep in (i,j)]
            if any(not np.array_equal(clips[0][2][k][0],clips[1][2][k][0]) for k in VIEWS):continue
            pred=[];truth=[]
            for q,a,v in clips:
                z=model.encode({k:v[k][0,::-1] for k in VIEWS},{k:v[k][1:,::-1] for k in VIEWS})
                pred.append(model.infer(z,q[0],'A')[:,:3].sum(0));truth.append(a[:,:3].sum(0))
            delta=pred[0]-pred[1];target=truth[0]-truth[1]
            cr=cos(delta,target);resp=float(delta@target/(target@target))
            if cr<.9 or resp<.75 or cos(*pred)>.6:continue
            write_json('pair.json',dict(task=task,context=ctx,ids=[i,j],distance_px=dist,oracle_cos=cr,oracle_response=resp,
                oracle_between=cos(*pred),gt_between=cos(*truth),seed=173),folder)
            db.close();return
    raise RuntimeError('No sufficiently separated Train fork')


if __name__=='__main__':main(Path(sys.argv[1]))
