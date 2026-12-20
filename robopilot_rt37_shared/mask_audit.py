"""Quantify overlap with the projected gripper veto, not segmentation IoU."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import h5py
import cv2
import numpy as np
import json
from .reader import D,episodes
from .jaw import camera,envelope,veto
from common import save
cv2.setNumThreads(1)
def audit(ep):
    name=ep['episode_uid']
    folders=[('current',D/'annotations'),('first',D/'audit/first/annotations')]
    c=Counter()
    jobs={}
    for tag,d in folders:
        p=d/name
        if not p.with_suffix('.json').exists():
            if tag=='current':raise FileNotFoundError(p)
            continue
        meta=json.loads(p.with_suffix('.json').read_text())
        c[tag+'_episodes']+=1
        if tag=='current':assert meta['revision']==2
        with np.load(p.with_suffix('.npz')) as z:
            for s in meta['segments']:
                if s['kind']!='OBJECT':continue
                c[tag+'_segments']+=1
                key=s['reference']+'_'
                ts=sorted(int(x[len(key):]) for x in z.files if x.startswith(key))
                assert ts and ts[0]==s['reference_frame'] and ts[0]<=s['lo']
                for t in ts:
                    xy=z[key+str(t)]
                    assert xy.shape[0]==2 and xy.shape[1]>0
                    jobs.setdefault(t,[]).append((tag,xy,t==ts[0]))
    if not jobs:return c
    with h5py.File(ep['episode_path']) as f:
        jars=camera(f)
        rgb=f['observation/head_camera/rgb'][:]
        for t,at in jobs.items():
            img=cv2.imdecode(np.frombuffer(rgb[t],np.uint8),cv2.IMREAD_COLOR)
            v=veto(img,envelope(jars,t))
            for tag,(x,y),ref in at:
                hit=v[y,x].sum().item()
                if tag=='current':assert hit==0,(name,t,hit)
                src=tag+('_reference_' if ref else '_carry_')
                c[src+'masks']+=1
                c[src+'pixels']+=len(x)
                c[src+'vetoed']+=hit
                c[src+'majority_vetoed']+=int(hit*2>len(x))
    return c
def main():
    stats=Counter()
    with ProcessPoolExecutor(8) as pool:
        for s in pool.map(audit,episodes(),chunksize=8):stats.update(s)
    assert stats['current_episodes']==2500
    save(D/'reports/mask_audit.json',dict(stats))
    print(dict(stats))
if __name__=='__main__':main()
