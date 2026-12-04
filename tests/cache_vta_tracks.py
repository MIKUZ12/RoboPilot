"""Precompute only scheduled Train windows with the same CPU-offloaded frozen VAE."""
import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import torch
from open_wam.configs import load_experiment_config
from open_wam.data.raw_video import build_canonical_video_preprocessor
from open_wam.models.visual_tower.reference_assets import LingbotReferenceAssets
from vta_tracks_data import OUT,ROOT,VIEWS,Tracks


def cache_dir(stage):return OUT/f'stage{stage}'/'encoded_train'


def work(spec):
    stage,first,limit,rank,count=spec
    torch.set_num_threads(4)
    cfg=load_experiment_config(ROOT/'ckpt/OpenWAM-VTA-LIBERO10/resolved_config.yaml',checkpoint_runtime_compat=False)
    db=Tracks();pre=build_canonical_video_preprocessor(cfg.data)
    vae=LingbotReferenceAssets.maybe_load(replace(cfg.backbone,load_text_conditioning=False))
    folder=cache_dir(stage);folder.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for slot in range(first+rank,limit,count):
            path=folder/f'{slot}.pt'
            if path.exists():continue
            case=db.train_case(slot,stage);src,task,ep,t,h,_=case
            q,a,views=db.clip(src,task,ep,t-h,h+16)
            cb=pre({n:torch.from_numpy(views[k]) for n,k in zip(cfg.data.camera_names,VIEWS,strict=True)})
            z=vae.encode_video(cb.video,placements=cb.placements,reset_cache=True)
            tmp=path.with_suffix('.tmp')
            torch.save(dict(case=case,z=z.cpu().contiguous(),q=torch.from_numpy(q),a=torch.from_numpy(a)),tmp)
            tmp.replace(path)
    db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',type=int,required=True);p.add_argument('--first',type=int,required=True)
    p.add_argument('--limit',type=int,required=True);p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    with get_context('fork').Pool(args.workers) as pool:
        pool.map(work,[(args.stage,args.first,args.limit,k,args.workers) for k in range(args.workers)])
