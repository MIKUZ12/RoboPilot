"""Post-sampling RGB augmentation using the vendored OpenWAM video transform."""
from pathlib import Path
import random, os, hashlib
from functools import lru_cache
import numpy as np
import torch
import h5py
from PIL import Image
from openwam.dataloader.transforms.video import VideoColorJitter
from openwam.dataloader.robotwin import RoboTwinDataset, _resolve_prompt
from robopilot_rt37_shared.fast import state, mask
from robopilot_rt37_shared.data import TrainingRows, WindowSampler, side, spatial
from robopilot_rt37_shared.reader import CAMS
from .stage import HDF,HW
TICKS=tuple(range(0,33,4))

class DrawSampler(WindowSampler):
    def __iter__(self):
        # A draw ID, not the window index, determines the augmentation. Repeated windows
        # in the same epoch get fresh colors. Resuming preserves the exact sequence.
        first=self.offset*self.batch
        for j,index in enumerate(super().__iter__(),start=first):
            yield (index,self.epoch*self.n+j*self.world+self.rank)

@lru_cache(32)
def raw(uid,folder,n):
    f=Path(folder)/(uid+'.rgb')
    return np.memmap(f,mode='r',dtype='u1',shape=(n,*HW))

def frames(uid,t,n,folder):
    if folder is not None:
        a=raw(uid,folder,n)
        return [Image.fromarray(a[min(t+j,n-1)]) for j in TICKS]
    r=object.__new__(RoboTwinDataset)
    r.height,r.width=HW[:2]
    r.camera_layout=r.cameras=CAMS
    with h5py.File(HDF/(uid+'.hdf5'),'r') as f:
        frames=r._read_multiview_frames(f,CAMS,t,min(n,t+33))
    return [frames[min(j,len(frames)-1)] for j in TICKS]

def jitter_key(seed,draw):
    return int.from_bytes(hashlib.blake2b(f'rt37-cj:{seed}:{draw}'.encode(),digest_size=8).digest(),'big')

class RGBRows(TrainingRows):
    def __init__(self, cfg):
        super().__init__(preencoded=False)
        self.seed=cfg['training']['seed']
        self.params={k:cfg['color_jitter'][k] for k in ('brightness','contrast','saturation','hue')}
        assert cfg['color_jitter']['enabled'] and cfg['color_jitter']['probability']==1.0 and self.params['hue']==0
        self.transform=VideoColorJitter(**self.params).train()
        self.folder=os.environ.get('JITTER_RGB')
        if self.folder and (Path(self.folder)/'direct').exists():self.folder=None

    def __getitem__(self,key):
        i,draw=key
        row=self.table.slice(i,1).to_pylist()[0]
        uid,t=row['episode_uid'],row['t']
        a,text=state(uid)
        left=len(a)-t
        assert left>=2 and a.shape[1]==80
        ep=uid.split('__')[-1]
        video=frames(uid,t,len(a),self.folder)
        old=random.getstate()
        try:
            key=jitter_key(self.seed,draw)
            random.seed(key)
            jittered=self.transform.apply(dict(video=video))['video']
            random.seed(key ^ 0x52503337)
            prompt=_resolve_prompt({ep+'.json':{'seen':text}},ep+'.hdf5','train',row['task_name'])
        finally:random.setstate(old)
        rgb=torch.from_numpy(np.stack(jittered))
        ix=torch.arange(1,33)
        features=spatial(row,*side(uid))
        return dict(prompt=prompt,clip=rgb,proprio=a[t:t+1].clone(),proprio_mask=mask[None].clone(),
                    action=a[(t+ix).clamp_max(len(a)-1)],action_mask=(ix<left)[:,None]&mask[None],
                    video_mask=torch.arange(0,33,4)<left,
                    **{k:torch.from_numpy(v) for k,v in features.items()})
