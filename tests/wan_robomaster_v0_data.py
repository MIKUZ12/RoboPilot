"""Read and index only the admitted, synchronized Train corpus for V0."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from idm_book_data import ROOT, VIEWS, write_json
from pilot_wan_robomaster_rebuild import target_window


CANONICAL=ROOT/'experiments/wan-robomaster-canonical-65xMcyhM'
SPLIT=ROOT/'experiments/idm-asymmetric-r1/split.json'
PHASE=('free','approach','grasp','carry','release','post')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def mirror(path):
    """Resolve a historical Team Root path under the current project root."""
    key=Path(path)
    for root in (ROOT,Path('/ML-vePFS/novel_rd/jesse'),Path('/manifoldai-infra-infra/jesse')):
        if key.is_relative_to(root):
            return ROOT/key.relative_to(root)
    raise ValueError(f'Path is outside the configured Team Roots: {key}')


def split(name):
    assert name in ('train','val')
    return read(SPLIT)['splits'][name]


def window(row,t):
    sl=slice(t,t+17)
    with h5py.File(mirror(row['path']),'r') as f:
        assert 0<=t<=len(f['proprio'])-17
        stage=f['phase'][:]
        names=[n.decode() for n in f['names'][:]]
        obj=target_window(stage,t,names,row.get('object_name'))
        index=max(obj,0)
        masks=np.unpackbits(f['mask_bits'][t,[0,index+1]],axis=-1,count=128).astype(bool)
        if obj<0:
            masks[1]=False
        flag=(stage[sl,index]==2) if obj>=0 else np.zeros(17,dtype=bool)
        data=dict(q=f['proprio'][t],arm=f['arm_uv'][sl],obj=f['obj_uv'][sl,index],interacting=flag,masks=masks)
        if row['source']=='cf':
            data['views']={k:f[k][sl] for k in VIEWS}
        else:
            assert f['frame_ok'][sl].all()
            with h5py.File(mirror(row['raw']),'r') as raw:
                obs=raw[f"data/demo_{row['episode']}/obs"]
                data['views']={k:np.ascontiguousarray(obs[k][sl][:,::-1]) for k in VIEWS}
    return data


def index(row):
    path=mirror(row['path']).resolve(strict=True)
    assert path.is_relative_to(CANONICAL/row['source']) and sha(path)==row['sha256'],path
    with h5py.File(path,'r') as f:
        info=json.loads(f.attrs['provenance'])
        assert info['episode']==row['episode'] and info['task']==row['task'] and info['source']==row['source']
        n=int(row['frames'])
        assert f['proprio'].shape==(n,8) and f['actions'].shape==(n-1,7) and f['arm_uv'].shape==(n,2)
        assert f['mask_bits'].shape[0]==n and f['mask_bits'].shape[-2:]==(128,16)
        if row['source']=='cf':
            assert info['fork_hash']==row['fork_hash'] and n==129
            assert all(f[v].shape==(n,128,128,3) and f[v].dtype==np.uint8 for v in VIEWS)
            starts=np.arange(113)
        else:
            starts=f['valid_window_starts'][:]
            assert len(starts)==row['valid_windows']
            assert np.lib.stride_tricks.sliding_window_view(f['frame_ok'][:],17)[starts].all()
            raw=mirror(row['raw']).resolve(strict=True)
            assert raw.is_relative_to(ROOT/'dataset/libero_10')
            with h5py.File(raw,'r') as file:
                obs=file[f"data/demo_{row['episode']}/obs"]
                assert all(obs[k].shape[0]>=n and obs[k].shape[1:]==(128,128,3) for k in VIEWS)
        arm=f['arm_xyz'][:]
        obj=f['objects'][:]
        held=f['held'][:]
        phase=f['phase'][:]
        xyz=np.concatenate((arm[:,None],obj),axis=1)
        ix=starts[:,None]+np.arange(17)
        movement=np.linalg.norm(xyz[ix]-xyz[starts,None],axis=-1).max(axis=(1,2))
        assert np.isfinite(movement).all()
        steps=[]
        for i,t in enumerate(starts):
            t=int(t)
            active=phase[t:t+17]
            grips=held[t:t+17].any(1)
            if (grips[:-1]&~grips[1:]).any() and not grips[-1]:category=4
            elif (~grips[:-1]&grips[1:]).any():category=2
            elif grips.any() or (active==2).any():category=3
            elif (active==1).any():category=1
            elif (active==3).any():category=5
            else:category=0
            portion=min(2,3*t//max(1,n-16))
            mm=round(1000*float(movement[i]),2)
            steps.append([t,mm,portion,category])
    result={k:row[k] for k in ('source','task','episode','path','sha256','frames')}
    result['path']=str(path)
    if row['source']=='cf':
        result.update(fork_hash=row['fork_hash'],context=row['context']['context_id'],object_name=row['branch'].get('object_name'))
    else:
        result['raw']=str(raw)
    return dict(**result,windows=steps)


def build(out,workers):
    manifest=CANONICAL/'train_manifest.json'
    old=read(manifest)
    assert old['admitted'] and old['version']=='libero10-train-canonical-fork-v1'
    assert old['split']=='train' and old['scope']=='full' and mirror(old['source_split']).resolve()==SPLIT.resolve()
    legal=split('train')
    cf=[row for f in old['forks'] for row in f['branches']]
    ex=[e for e in old['experts'] if e['valid_windows']]
    faults={j['episode'] for f in old['forks'] for j in f['faults']}
    allowed=set(legal['samples'])
    cf_ids={x['episode'] for x in cf}
    assert len(cf_ids)==len(cf)==3399 and len(faults)==37 and not cf_ids&faults and cf_ids|faults==allowed
    assert {(a['task'],a['episode']) for a in ex}=={tuple(x) for x in legal['experts']} and len(ex)==442
    assert {p['context']['context_id'] for p in cf}<=set(legal['contexts'])
    with ThreadPoolExecutor(workers) as pool:
        rows=list(pool.map(index,cf+ex))
    counts=Counter((r['source'],PHASE[p],b, 'dynamic' if mm>=30 else 'static' if mm<10 else 'moderate')
                   for r in rows for _,mm,b,p in r['windows'])
    write_json('train_index.json',dict(source=str(manifest),manifest_sha256=sha(manifest),canonical_version=old['version'],
        fork_hashes_unchanged=True,records=rows,legal_split=str(SPLIT),verified_files=len(rows),
        available_windows=[[list(k),v] for k,v in sorted(counts.items())],
        motion_definition='max 3D arm or goal-object displacement from start in the 17 synchronized frames; dynamic >=30 mm'),out)
    print('validated canonical files and hashes',len(rows),flush=True)


class Sampler:
    def __init__(self,index_path,world,seed=7331):
        self.records=read(index_path)['records']
        self.world=world
        self.seed=seed
        self.pools={}
        for source in ('cf','expert'):
            self.pools[source]={k:[] for k in ('full','dynamic','middle','late')}
        for r in self.records:
            full=r.pop('windows')
            for key,starts in (('full',full),('dynamic',[x for x in full if x[1]>=30]),
                    ('middle',[x for x in full if x[1]>=30 and x[2]==1]),('late',[x for x in full if x[1]>=30 and x[2]==2])):
                if starts:
                    self.pools[r['source']][key].append((r,starts))
        self.uniform={}
        for name,factor in (('cf',2),('expert',1)):
            g=np.random.default_rng([seed,factor])
            n=len(self.pools[name]['full'])
            repeats=(2000*world*factor+n-1)//n
            self.uniform[name]=np.concatenate([g.permutation(n) for _ in range(repeats)])
        assert all(self.pools[x][key] for x,key in [('cf','dynamic'),('cf','middle'),('cf','late'),('expert','dynamic')])

    def draw(self,step,rank):
        g=np.random.default_rng([self.seed,step,rank]); position=(step-1)*self.world+rank
        def take(source,group,episode=None):
            pool=self.pools[source][group]
            row,windows=pool[int(g.integers(len(pool))) if episode is None else episode]
            t,mm,b,p=windows[int(g.integers(len(windows)))]
            return dict(row=row,anchor=t,motion_mm=mm,third=b,phase=PHASE[p],stratum=group)
        entries=[take('cf','full',int(i)) for i in self.uniform['cf'][2*position:2*position+2]]
        entries.extend(take('cf',k) for k in ('dynamic','middle','late','late'))
        entries.extend((take('expert','full',int(self.uniform['expert'][position])),take('expert','dynamic')))
        return [dict(**e,noise_seed=int(g.integers(1,2**31))) for e in entries]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    build(a.out.resolve(),a.workers)
