"""Prefetch frozen Wan VAE encodings for the selected mixed-training reservoir."""
import argparse
import os
from pathlib import Path
from dataclasses import replace

import torch

from open_wam.configs import load_experiment_config
from open_wam.data.raw_video import build_canonical_video_preprocessor
from open_wam.models.visual_tower.reference_assets import LingbotReferenceAssets
from diagnose_b1_place import read
from idm_book_data import VIEWS
from vta_robot_pretrain_ablation import OLD
from vta_tracks_data import Tracks


def run(folder,rank,world):
    config=load_experiment_config(OLD/'resolved_config.yaml',checkpoint_runtime_compat=False)
    pre=build_canonical_video_preprocessor(config.data)
    vae=LingbotReferenceAssets.maybe_load(replace(config.backbone,load_text_conditioning=False))
    db=Tracks()
    index=read(folder/'data_index.json')
    out=folder/'expert_latents'
    out.mkdir(exist_ok=True)
    queue=[]
    for demo in index['experts']:
        task,no=demo['task'],demo['demo']
        assert [task,no] in db.splits['train']['experts']
        queue.extend((task,no,t) for ts in demo['windows'].values() for t in ts)
    with torch.inference_mode():
        for count,(task,no,t) in enumerate(queue[rank::world],1):
            if (folder/'train_done.json').exists() or (folder/'pause.request').exists():
                break
            name=out/f'{task}_{no}_{t}.pt'
            if name.exists():
                continue
            q,_,views=db.clip('expert',task,no,t)
            batch=pre({n:torch.from_numpy(views[k]) for n,k in zip(config.data.camera_names,VIEWS,strict=True)})
            z=vae.encode_video(batch.video,placements=batch.placements,reset_cache=True)
            assert z.shape==(1,48,5,8,16)
            tmp=name.with_suffix(f'.{os.getpid()}.tmp')
            torch.save(dict(z=z.cpu(),q=torch.from_numpy(q[0]),uv=torch.from_numpy(db.uv(task,q[:,:3]))),tmp)
            os.replace(tmp,name)
            if count%250==0:
                print('cached expert',rank,count,flush=True)
    db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--rank',type=int,required=True)
    p.add_argument('--world',type=int,required=True)
    a=p.parse_args()
    run(a.folder,a.rank,a.world)
