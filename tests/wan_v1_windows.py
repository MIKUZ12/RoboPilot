"""Train windows. Only the current instance mask, pad path and binary command enter Wan."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from audit_wan_v1_data import V0, CANON
from wan_v1_network import Condition

VIEWS = ("agentview_rgb","eye_in_hand_rgb")


def selected_target(row, names, phase, t):
    explicit=row.get("object_name")
    if explicit in names:
        return names.index(explicit)
    if explicit:
        raise ValueError(f"Unknown explicit object {explicit!r}; candidates {names}")
    # Canonical PRE/INTERACT/POST derives object association from the episode.
    # Use it only to bind a current instance, never feed phase or future masks.
    held=np.flatnonzero(phase[t]==2)
    if len(held)==1:
        return int(held[0])
    candidates=[(abs(int(k)-t),j) for j in range(len(names)) for k in np.flatnonzero(phase[:,j]==2)]
    if not candidates:
        return None
    d=min(candidates)[0]
    ids={j for distance,j in candidates if distance==d}
    return next(iter(ids)) if len(ids)==1 else None


def augment(uv, commands, seed):
    g=np.random.default_rng(seed)
    angles=g.uniform(0,2*np.pi,2)
    dirs=np.stack((np.cos(angles),np.sin(angles)),axis=-1)
    u=np.linspace(0,1,len(uv))
    offsets=np.sin(np.pi*u)[:,None]**2*(dirs[0]+np.cos(np.pi*u)[:,None]*dirs[1])
    offsets *= g.uniform(1,3)/max(np.linalg.norm(offsets,axis=-1).max(),1e-8)
    for t in np.flatnonzero(np.diff(commands))+1:
        offsets *= np.clip((abs(np.arange(len(uv))-t)-2)/4,0,1)[:,None]
    offsets[[0,-1]]=0
    inside=((uv>=0)&(uv<=127)).all(1)
    changed=uv.copy()
    changed[inside]=np.clip(uv[inside]+offsets[inside],0,127)
    return changed


class Windows:
    def __init__(self, out):
        rows=json.loads((V0/"train_index.json").read_text())["records"]
        for row in rows:
            del row["windows"]
        self.pool={}
        self.by_cf={}
        with (out/"train_windows.jsonl").open() as f:
            for row,line in zip(rows,f,strict=True):
                verified=json.loads(line)
                s=row["source"]
                assert (s,row["task"],row["episode"])==tuple(verified[k] for k in ("source","task","episode"))
                for t,category,stationary in zip(verified["valid_starts"],verified["categories"],verified["stationary"],strict=True):
                    record=(row,t,category,stationary)
                    self.pool.setdefault((s,category>=2),[]).append(record)
                    if s=="cf" and t==0:
                        self.by_cf[row["episode"]]=record
        forks=json.loads((CANON/"train_manifest.json").read_text())["forks"]
        self.pairs=[p for f in forks for p in f["pairs"] if p["valid_pair"] and p["same_initial"] and p["start"]==0
                    and all(i in self.by_cf for i in p["branches"]) and p["eef_last_px"]>=4
                    and all(self.by_cf[i][2]<2 for i in p["branches"])]
        assert self.pairs

    def draw(self,step,rank):
        # Four ranks, two FM branches each with exactly 10 CF, six experts and four event windows.
        samples=[]
        for side in range(2):
            g=np.random.default_rng([173,step,rank,side])
            nc=2+int((rank+side+step)%2==0)
            sources=["cf"]*nc+["expert"]*(4-nc)
            event_idx=int(g.integers(0,nc)) if (rank+step)%2==0 else int(g.integers(nc,4))
            fork_sample=(rank+step)%4==1
            pair=self.pairs[int(g.integers(len(self.pairs)))] if fork_sample else None
            for j,s in enumerate(sources):
                pool=self.pool[s,j==event_idx]
                entry=pool[int(g.integers(len(pool)))]
                if pair is not None and j<2:
                    entry=self.by_cf[pair["branches"][j]]
                row,t,cat,stationary=entry
                samples.append((row,t,dict(side=("video","action")[side],source=s,episode=row["episode"],task=row["task"],
                        t=t,category=cat,stationary=stationary,fork=row.get("fork_hash"),
                        paired_start=pair is not None and j<2,augment=(j+rank+step)%2==0,seed=int(g.integers(2**31)))))
        return samples


def window(entry):
    row,t,meta=entry
    sl=slice(t,t+17)
    with h5py.File(row["path"],"r") as f:
        q=f["proprio"][t]
        a=f["actions"][t:t+16]
        cmd=a[:,-1]
        assert np.all(np.isin(cmd,(-1,1))) and np.count_nonzero(np.diff(cmd))<=1
        grip=np.stack((cmd<0,cmd>0),axis=-1)
        uv=f["arm_uv"][t+1:t+17].astype(np.float32)
        names=f["names"].asstr()[:].tolist()
        target=selected_target(row,names,f["phase"][:],t)
        arm=np.unpackbits(f["mask_bits"][t,0],axis=-1,count=128)
        obj=np.unpackbits(f["mask_bits"][t,target+1],axis=-1,count=128) if target is not None else np.zeros_like(arm)
        if row["source"]=="cf":
            views=[f[k][sl] for k in VIEWS]
        else:
            assert f["frame_ok"][sl].all()
            with h5py.File(row["raw"],"r") as raw:
                demo=raw[f"data/demo_{row['episode']}"]
                assert np.array_equal(a,demo["actions"][t+1:t+17])
                views=[demo["obs"][k][sl][:,::-1].copy() for k in VIEWS]
    used=augment(uv,cmd,meta["seed"]) if meta["augment"] else uv
    meta=dict(meta,object=names[target] if target is not None else None,object_visible=bool(obj.any()),
              max_augment_px=float(np.linalg.norm(used-uv,axis=-1).max()),path_delta_px=(uv[-1]-uv[0]).tolist())
    return views,q,a,arm[None],obj[None],used,grip,meta


def batch(model,entries,*,anchor_only=False):
    records=[window(e) for e in entries]
    b=len(records)
    views={name:torch.from_numpy(np.stack([r[0][i][:1] if anchor_only else r[0][i] for r in records]))
           for i,name in enumerate(model.config.data.camera_names)}
    z=model.encode(views)
    assert z.shape==(b,48,1 if anchor_only else 5,8,16)
    def arr(i):
        return torch.tensor(np.stack([r[i] for r in records]),device=z.device,dtype=torch.float32)
    return z,arr(1),arr(2),Condition(*(arr(i) for i in range(3,7))),[r[-1] for r in records]
