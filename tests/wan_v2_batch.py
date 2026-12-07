"""Train-only operation-balanced sampler. The model receives no event times."""
from collections import defaultdict
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from wan_v2_train_geometry import INDEX,pad_positions,project,xml_camera
from wan_v2_spatial import Intent,path_features,region_masks

VIEWS=('agentview_rgb','eye_in_hand_rgb')
TYPES=('Pick','Place','Free Motion','Recovery')
QUOTA=(.4,.3,.25,.05)


def sketch(uv,seed,blocked):
    feat=path_features(uv);p=feat[:,:2].astype(np.float64)*127
    rng=np.random.default_rng(seed);draw=rng.random()
    level=('exact','light','moderate')[seed[4]] if len(seed)>4 else ('exact' if draw<.5 else 'light' if draw<.8 else 'moderate')
    if level=='exact' or feat[:,2].max()==0:return feat,level,0.
    mag=rng.uniform(*( (1.,3.) if level=='light' else (3.,6.) ))
    s=feat[:,2];ang=rng.uniform(0,2*np.pi,2)
    d=np.stack((np.cos(ang),np.sin(ang)),1)
    offset=np.sin(np.pi*s[:,None])**2*(d[0]+np.cos(np.pi*s[:,None])*d[1])
    # Pin endpoints and large turns. The proposal never edits the physical supervision.
    corner=np.where((feat[1:,3:5]*feat[:-1,3:5]).sum(1)<.85)[0]+1
    for idx in corner:offset*=np.minimum(1.,np.abs(np.arange(32)-idx)/3)[:,None]
    offset*=mag/max(np.linalg.norm(offset,axis=1).max(),1e-12)
    candidate=p+offset
    def raster(poly):
        return np.vstack([np.linspace(a,b,1+max(1,int(np.ceil(np.linalg.norm(b-a)*2))))
                          for a,b in zip(poly[:-1],poly[1:],strict=True)]).round().astype(int)
    def crossed(poly):
        pts=raster(poly);return set(map(tuple,pts[blocked[pts[:,1],pts[:,0]]]))
    if ((candidate<0)|(candidate>127)).any() or crossed(candidate)-crossed(p.clip(0,127)):
        return feat,level,0.
    # Reject reversals and newly intersecting nonadjacent segments.
    ab=np.diff(candidate,axis=0);orig=np.diff(p,axis=0)
    if ((ab*orig).sum(-1)<0).any():return feat,level,0.
    def crosses(curve):
        a=curve[:-1,None];b=curve[1:,None];c=curve[None,:-1];d=curve[None,1:]
        def cross(v,w):return v[:,:,0]*w[:,:,1]-v[:,:,1]*w[:,:,0]
        return (cross(b-a,c-a)*cross(b-a,d-a)<0)&(cross(d-c,a-c)*cross(d-c,b-c)<0)
    if np.triu(crosses(candidate)&~crosses(p),2).any():return feat,level,0.
    changed=path_features(candidate)
    realized=float(np.linalg.norm((changed[:,:2]-feat[:,:2])*127,axis=1).max())
    low,high=(1.,3.) if level=='light' else (3.,6.)
    if not low<=realized<=high:return feat,level,0.
    return changed,level,realized


class Windows:
    def __init__(self,out):
        config = Path(out) / 'candidate_config.json'
        self.cf_per_rank = json.loads(config.read_text()).get('cf_per_rank', 3) if config.is_file() else 3
        if not 0 <= self.cf_per_rank <= 8:
            raise ValueError('cf_per_rank must be between 0 and the eight-window batch size')
        self.rows=json.loads(INDEX.read_text())['records']
        self.pool=defaultdict(list);self.cams={}
        for line in (Path(out)/'train_operations.jsonl').read_text().splitlines():
            op=json.loads(line);self.pool[op['source'],op['operation']].append(op)

        self.aug_bank={}
        bank=Path(out)/'augmentation_bank.jsonl'
        if bank.is_file():
            by_key={(op['row'],op['start']):op for ops in self.pool.values() for op in ops}
            self.aug_pool=defaultdict(list)
            for line in bank.read_text().splitlines():
                rec=json.loads(line);key=(rec['row'],rec['start']);op=by_key[key]
                self.aug_bank[key]=rec['seeds']
                for lvl,seeds in enumerate(rec['seeds']):
                    if seeds:self.aug_pool[op['source'],op['operation'],lvl].append(op)

    def draw(self,step,rank):
        rng=np.random.default_rng([173,step,rank])
        entries=[]
        for i in range(8):
            src='cf' if i<self.cf_per_rank else 'expert'
            typ=rng.choice(TYPES,p=QUOTA)
            pool=self.pool[src,typ];op=pool[int(rng.integers(len(pool)))]
            seed=[173,step//64,op['row'],op['start']]
            if self.aug_bank:
                level=int(rng.choice(3,p=(.5,.3,.2)))
                choices=self.aug_pool[src,typ,level]
                if not choices:raise ValueError(f'no qualified sketches for {src}/{typ}/{level}')
                op=choices[int(rng.integers(len(choices)))]
                instances=self.aug_bank[op['row'],op['start']][level]
                seed=instances[int(rng.integers(len(instances)))]
            start=int(rng.choice(op['starts']))
            entries.append((op,start,seed))
        return entries

    def load(self,entry):
        op,t,seed=entry;row=self.rows[op['row']];sl=slice(t,t+17);j=op['object_id']
        with h5py.File(row['path']) as f:
            q=f['proprio'][t];a=f['actions'][t:t+16]
            masks=np.unpackbits(f['mask_bits'][sl],axis=-1,count=128).astype(bool)
            first=np.unpackbits(f['mask_bits'][op['start']],axis=-1,count=128).astype(bool)
            other=[k for k in range(1,len(first)) if j is None or k!=j+1]
            blocked=first[other].any(0)
            uv=f['arm_uv'][op['start']:op['sketch_end']+1]
            p,level,mag=sketch(uv,seed,blocked)
            if row['source']=='cf':
                cam=(f['camera_position'][t,0],f['camera_rotation'][t,0],f['camera_fovy'][0])
                views=[f[k][sl] for k in VIEWS]
            else:
                assert f['frame_ok'][sl].all()
                with h5py.File(row['raw']) as raw:
                    demo=raw[f"data/demo_{row['episode']}"]
                    assert np.array_equal(a,demo['actions'][t+1:t+17])
                    if op['row'] not in self.cams:self.cams[op['row']]=xml_camera(demo.attrs['model_file'])
                    cam=self.cams[op['row']]
                    views=[demo['obs'][k][sl][:,::-1].copy() for k in VIEWS]
            kp,ok=project(pad_positions(q),*cam)
            arm=masks[:,0];obj=np.zeros_like(arm) if j is None else masks[:,j+1]
        close=op['grip']=='CLOSE'
        fields=(p,obj[0,None],[not close,close],q,kp,ok)
        meta=dict(source=row['source'],task=row['task'],episode=row['episode'],operation=op['operation'],op_start=op['start'],
                  t=t,grip=op['grip'],object_id=j,fork=row.get('fork_hash'),aug_seed=seed,aug_proposal=level,aug_max_px=mag)
        return views,fields,a,arm,obj,meta

    def batch(self,entries,cfg,device):
        records=[self.load(e) for e in entries]
        views={name:torch.from_numpy(np.stack([r[0][j] for r in records]))
               for j,name in enumerate(cfg.data.camera_names)}
        def tensor(x,dtype):return torch.as_tensor(np.stack(x),device=device,dtype=dtype)
        cond=Intent(*(tensor([r[1][i] for r in records],torch.float32) for i in range(6)))
        moving,near=region_masks(*(tensor([r[i] for r in records],torch.bool) for i in (3,4)))
        return views,cond,tensor([r[2] for r in records],torch.float32),moving,near,[r[-1] for r in records]
