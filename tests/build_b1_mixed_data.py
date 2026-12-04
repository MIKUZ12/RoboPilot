"""Freeze a phase-stratified Train panel and validate each CF pair with frozen A."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import torch

from idm_book_data import ROOT, VIEWS
from idm_book_policy import FrozenIDM
from vta_cf_ablation_data import save, verify_split
from vta_tracks_data import OUT, Tracks, cos
from diagnose_b1_place import read


def expert_windows(db):
    episodes = []
    for task in db.paths:
        with h5py.File(db.paths[task]) as store:
            for task_id, number in db.splits['train']['experts']:
                if task_id != task:
                    continue
                group = store[f'data/demo_{number}']
                actions = group['actions'][1:]
                pos = np.asarray(group['obs']['ee_pos'])
                end = len(actions)
                close = np.flatnonzero(actions[:,6] > 0)
                first_close = int(close[0]) if close.size else end
                target = np.median(pos[-8:,:2],axis=0)
                # Occupancy/phase proxies use only this Train episode's original data.
                by_stage = defaultdict(list)
                for t in range(end-15):
                    k = t+8
                    if k >= .82*end:
                        stage = 'tail'
                    elif k < first_close-6 and (actions[t:t+16,6]<0).all():
                        stage = 'open'
                    elif k <= first_close+24:
                        stage = 'lift_transition'
                    elif task==9 and np.linalg.norm(pos[k,:2]-target) < .1:
                        stage = 'near_slot'
                    else:
                        stage = 'carry'
                    by_stage[stage].append(t)
                rng=np.random.default_rng([940,task,number])
                # Keep a reproducible sliding-window reservoir to limit redundant VAE encoding.
                limit=8 if task==9 else 3
                windows = {stage: sorted(map(int,rng.choice(ts,size=min(limit,len(ts)),replace=False))) for stage,ts in by_stage.items()}
                assert windows
                episodes.append(dict(task=task,demo=number,controls=end,windows=windows,
                    candidates={stage:len(ts) for stage,ts in by_stage.items()}))
    assert len(episodes)==442
    return episodes


def candidate_pairs(db):
    import json
    contexts={row['context_id']:row for row in map(json.loads,(ROOT/'dataset/LIBERO-CF64k/contexts.jsonl').open())}
    groups=defaultdict(list)
    for ep in db.splits['train']['samples']:
        groups[db.samples[ep]['context_id']].append(ep)
    by_ctx={}
    for ctx, ids in groups.items():
        if len(ids)<2:
            continue
        task=contexts[ctx]['task_id']; valid={}
        for ep in sorted(ids):
            q,a,_=db.clip('cf',task,ep,0,images=False)
            p=db.uv(task,q[:,:3]); move=a[:,:3].sum(0)
            if np.linalg.norm(move)>=.5 and ((p>=1)&(p<=126)).all():
                valid[ep]=(q[0],p[-1],move)
        candidates=[]
        for i,j in combinations(valid,2):
            a,b=valid[i],valid[j]
            distance=float(np.linalg.norm(a[1]-b[1]));direction=cos(a[2],b[2])
            if distance>=8 and direction<=.5 and np.array_equal(a[0],b[0]):
                c=contexts[ctx]
                candidates.append(dict(task=task,context=ctx,ids=[i,j],parent=c['parent_id'],
                    prefix_frames=c['state_length'],separation_px=distance,gt_between=direction))
        if candidates:
            target=(18,36,55)[ctx%3]
            by_ctx[ctx]=sorted(candidates,key=lambda r:abs(r['separation_px']-target))
    return by_ctx


def index(out):
    db=Tracks()
    verify_split(db)
    ex=expert_windows(db)
    by_ctx=candidate_pairs(db)
    val=read(OUT/'panel.json')['pairs']
    assert all(p['context'] in db.splits['val']['contexts'] and all(i in db.splits['val']['samples'] for i in p['ids']) for p in val)
    save(out/'data_index.json',dict(experts=ex,candidates=by_ctx,val=val))
    print('CF eligible contexts',len(by_ctx),'CF candidate pairs',sum(map(len,by_ctx.values())),
          'task counts',Counter(r[0]['task'] for r in by_ctx.values()),flush=True)
    db.close()


def oracle(out, rank, world):
    db=Tracks();verify_split(db)
    data=read(out/'data_index.json')
    candidates=list(data['candidates'].values())[rank::world]
    model=FrozenIDM()
    good=[];rejected=[];tasks=Counter();bins=Counter();parents=Counter()
    cache=out/'cf_latents';cache.mkdir(exist_ok=True)
    while candidates:
        eligible=[rs for rs in candidates if rs]
        if not eligible:
            break
        def priority(rs):
            r=rs[0];key=r['task'],min(r['prefix_frames']//40,4)
            return tasks[r['task']],bins[key],parents[r['parent']],abs(r['separation_px']-(16,30,48)[len(good)%3]),r['context']
        selection=min(eligible,key=priority)
        r=selection.pop(0)
        assert all(i in db.splits['train']['samples'] for i in r['ids'])
        clips=[db.clip('cf',r['task'],i,0) for i in r['ids']]
        if not all(np.array_equal(clips[0][2][key][0],clips[1][2][key][0]) for key in VIEWS):
            rejected.append({**r,'reason':'not pixel-identical'});continue
        truth=[];pred=[];latents=[]
        for q,a,views in clips:
            z=model.encode({k:views[k][0,::-1] for k in VIEWS},{k:views[k][1:,::-1] for k in VIEWS})
            latents.append(z.detach().to('cpu').clone())
            truth.append(a[:,:3].sum(0))
            pred.append(model.infer(z,q[0],'A')[:,:3].sum(0))
        p=pred[0]-pred[1];g=truth[0]-truth[1]
        own=[cos(a,b) for a,b in zip(pred,truth)];cross=[cos(a,b) for a,b in zip(pred,truth[::-1])]
        r.update(oracle_cos=cos(p,g),oracle_response=float(p@g/(g@g)),oracle_own=own,oracle_cross=cross,
                 oracle_between=cos(*pred))
        if not (r['oracle_cos']>=.5 and r['oracle_response']>=.25 and all(a>b for a,b in zip(own,cross))):
            rejected.append({**r,'reason':'frozen A fails historical rule'})
            continue
        good.append(r)
        tasks[r['task']]+=1;bins[r['task'],min(r['prefix_frames']//40,4)]+=1;parents[r['parent']]+=1
        for ep,z in zip(r['ids'],latents):
            path=cache/f'{ep}.pt'
            if not path.exists():
                with path.open('xb') as f:torch.save(z,f)
    save(out/f'oracle_shard{rank}.json',dict(train=good,rejected=rejected))
    print('CF selected',len(good),tasks,'parents',len(parents),'rejects',len(rejected),flush=True)


def merge(out,world):
    data=read(out/'data_index.json')
    shards=[read(out/f'oracle_shard{r}.json') for r in range(world)]
    good=[v for s in shards for v in s['train']]
    rejected=[v for s in shards for v in s['rejected']]
    assert len(set(r['task'] for r in good))==10 and len(good)+len(rejected)==sum(map(len,data['candidates'].values()))
    good.sort(key=lambda r:(r['task'],r['context'],r['ids']))
    save(out/'manifest.json',dict(train=good,val=data['val'],experts=data['experts'],rejected=rejected,
        cf_oracle_rule='delta cosine >=0.5, projected response >=0.25, each branch closer to its own truth',
        split='experiments/idm-asymmetric-r1/split.json'))
    print('CF total accepted',len(good),'rejected',len(rejected),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('mode',choices=('index','oracle','merge'))
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--world',type=int,default=3)
    args=parser.parse_args()
    if args.mode=='index':index(args.folder)
    elif args.mode=='oracle':oracle(args.folder,args.rank,args.world)
    else:merge(args.folder,args.world)
