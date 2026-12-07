"""Build a Train-only sibling panel and retain the frozen-A eligibility audit."""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from idm_book_data import VIEWS, ROOT
from vta_tracks_data import Tracks, SPLIT, OUT, cos
from idm_book_policy import FrozenIDM

PREVIOUS = ROOT / "experiments/vta-single-pair-j6jCC7bK"
PAIR_RECORD = ROOT / "data_provenance/vta-single-pair-j6jCC7bK/pair.json"

def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)

def verify_split(db):
    meta = json.loads(SPLIT.read_text())
    splits = meta['splits']
    for key in ('parents','contexts','samples','experts'):
        sets = [{tuple(x) if isinstance(x,list) else x for x in splits[s][key]} for s in ('train','val','test')]
        assert all(a.isdisjoint(b) for a,b in combinations(sets,2)), key
    for key in ('family','benchmark_resets'):
        sets=[]
        for s in ('train','val','test'):
            item=set()
            for pid in splits[s]['parents']:
                p=meta['parents'][str(pid)]
                if key=='family': item.add(tuple(p[key]))
                else: item.update((p['task'],r) for r in p[key])
            sets.append(item)
        assert all(a.isdisjoint(b) for a,b in combinations(sets,2)),key
    assert all([9,ep] in db.splits['val']['experts'] for ep in (14,22,43))

def motion(views):
    """Raw RGB union on each camera; frames 1..16 map to four causal latent bins."""
    weights=[]; visual=[]
    for key in VIEWS:
        a,b=(v[key].astype(np.float32) for v in views)
        spatial=np.abs(a[1:]-b[1:]).mean(-1)
        temporal=np.maximum(np.abs(np.diff(a,axis=0)).mean(-1),np.abs(np.diff(b,axis=0)).mean(-1))
        union=np.maximum(spatial,temporal)
        expanded=np.stack([cv2.GaussianBlur(cv2.dilate(m,np.ones((5,5),np.uint8)),(9,9),2) for m in union])
        scale=max(float(np.percentile(expanded,95)),1.)
        raw=1+4*np.clip(expanded/scale,0,1)
        # [latent_time, physical_time, y_cell,y_sub,x_cell,x_sub].
        coarse=raw.reshape(4,4,8,16,8,16).mean((1,3,5))
        weights.append(coarse/coarse.mean())
        visual.append(coarse)
    return np.concatenate(weights,axis=-1)[None,None],visual

def visualize(folder,pair,clips,uv):
    w,raw=motion([c[2] for c in clips]);assert w.shape==(1,1,4,8,16)
    canvas=Image.new('RGB',(4*128,3*128))
    for b in range(2):
        img=Image.fromarray(clips[b][2][VIEWS[0]][0]);d=ImageDraw.Draw(img)
        d.line([tuple(p) for p in uv[b]],fill='cyan' if b==0 else 'orange',width=2)
        canvas.paste(img,(128*b,0))
    for view in range(2):
        for t in range(4):
            heat=np.uint8(np.clip((raw[view][t]-1)/4,0,1)*255)
            rgb=cv2.applyColorMap(cv2.resize(heat,(128,128)),cv2.COLORMAP_INFERNO)[:,:,::-1]
            ref=clips[0][2][VIEWS[view]][4*t+4]
            canvas.paste(Image.fromarray(np.uint8(.5*rgb+.5*ref)),(t*128,(view+1)*128))
    canvas.save(folder/f"trajectory_motion_{pair['context']}.jpg")

def main(folder):
    pair_record = PAIR_RECORD if PAIR_RECORD.is_file() else PREVIOUS / "pair.json"
    single = json.loads(pair_record.read_text())
    db=Tracks();verify_split(db)
    val=json.loads((OUT/'panel.json').read_text())['pairs']
    for p in val: assert all(i in db.splits['val']['samples'] for i in p['ids'])
    contexts={r['context_id']:r for r in map(json.loads,(ROOT/'dataset/LIBERO-CF64k/contexts.jsonl').open())}
    by_ctx=defaultdict(list)
    for i in db.splits['train']['samples']: by_ctx[db.samples[i]['context_id']].append(i)
    rows=[]
    for ctx,ids in by_ctx.items():
        if len(ids)<2: continue
        task=contexts[ctx]['task_id']; values={}
        for i in ids:
            q,a,_=db.clip('cf',task,i,0,images=False)
            uv=db.uv(task,q[:,:3]); d=a[:,:3].sum(0)
            if np.linalg.norm(d)>=.5 and ((uv>=1)&(uv<=126)).all():values[i]=(q[0],uv,d)
        for i,j in combinations(sorted(values),2):
            qa,ua,da=values[i];qb,ub,dd=values[j]
            dist=float(np.linalg.norm(ua[-1]-ub[-1]));angle=cos(da,dd)
            if dist<8 or angle>.5 or not np.array_equal(qa,qb): continue
            c=contexts[ctx];rows.append(dict(task=task,context=ctx,ids=[i,j],parent=c['parent_id'],
                prefix_frames=c['state_length'],separation_px=dist,gt_between=angle,
                diff_direction=(da-dd).tolist(),gripper_q=qa[-2:].tolist()))
    folder.joinpath('inputs').mkdir()
    # Balance task, fork size, parent and prefix stage without using learned treatment responses.
    picked=[];contexts_used=set();parent_used=set();rejected=[]
    model=FrozenIDM()
    while len(picked)<32:
        n=len(picked)
        candidates=[r for r in rows if r['context'] not in contexts_used]
        if not candidates:raise RuntimeError(f'Only {n} identifiable contexts')
        def priority(r):
            dist=r['separation_px']
            target=(65,35,15,48)[(n//10+n%10)%4]
            same=[x for x in picked if x['task']==r['task']]
            return (not (n==0 and r['ids']==single['ids']),len(same),r['parent'] in parent_used,
                    sum((x['prefix_frames']//30)==(r['prefix_frames']//30) for x in same),
                    abs(dist-target),r['context'],r['ids'])
        r=min(candidates,key=priority); rows.remove(r)
        clips=[db.clip('cf',r['task'],i,0) for i in r['ids']]
        if any(not np.array_equal(clips[0][2][k][0],clips[1][2][k][0]) for k in VIEWS):
            rejected.append(dict(**r,reason='current RGB differs'));continue
        truth=[];pred=[];uv=[]
        for q,a,v in clips:
            z=model.encode({k:v[k][0,::-1] for k in VIEWS},{k:v[k][1:,::-1] for k in VIEWS})
            pred.append(model.infer(z,q[0],'A')[:,:3].sum(0));truth.append(a[:,:3].sum(0));uv.append(db.uv(r['task'],q[:,:3]))
        d=pred[0]-pred[1];target=truth[0]-truth[1]
        r.update(oracle_cos=cos(d,target),oracle_response=float(d@target/(target@target)),
            oracle_between=cos(*pred),oracle_own=[cos(p,t) for p,t in zip(pred,truth)],
            oracle_cross=[cos(p,t) for p,t in zip(pred,truth[::-1])])
        if not (r['oracle_cos']>=.5 and r['oracle_response']>=.25 and all(a>b for a,b in zip(r['oracle_own'],r['oracle_cross']))):
            rejected.append(dict(**r,reason='frozen A failed historical following rule'));continue
        picked.append(r);contexts_used.add(r['context']);parent_used.add(r['parent'])
        visualize(folder/'inputs',r,clips,uv)
    assert picked[0]['ids']==single['ids'] and len(contexts_used)==32
    save(folder/'manifest.json',dict(train=picked,val=val,rejected=rejected,split=str(SPLIT),
        eligibility='Both current images and proprio equal; GT endpoint >=8px, action cosine <=0.5, both motions nontrivial, in image. Frozen A passes historical following rule.'))
    db.close()

if __name__=='__main__':main(Path(sys.argv[1]))
