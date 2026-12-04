"""Four-card MLP readiness check with native FM backward and no optimizer updates."""

import argparse
import os
from datetime import timedelta
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from idm_book_data import write_json
from train_wan_robomaster_v0_fm import Model
from wan_robomaster_v0_data import Sampler


def test(out):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==4 and torch.cuda.device_count()==4
    torch.cuda.set_device(rank)
    name=torch.cuda.get_device_name(rank)
    assert 'H20' in name,name
    dist.init_process_group('nccl',timeout=timedelta(minutes=12))
    try:
        model=Model(out/'mlp_probe',f'cuda:{rank}')
        sampler=Sampler(out/'train_index.json',world)
        measured=[]
        for repeat in range(2):
            tick=time.monotonic()
            _,sample=model.load_batch(sampler.draw(1+repeat,rank))
            torch.cuda.synchronize(rank)
            vae=time.monotonic()
            model.opt.zero_grad(set_to_none=True)
            with patch.object(dist,'is_initialized',return_value=False):
                loss,stats=model.flow(sample,audit=True)
                loss.mean().backward()
            torch.cuda.synchronize(rank)
            backward=time.monotonic()
            gradient=torch.cat([p.grad.reshape(-1) for p in model.params]);dist.all_reduce(gradient)
            torch.cuda.synchronize(rank)
            assert torch.isfinite(loss).all() and torch.isfinite(gradient).all()
            end=time.monotonic()
            measured.append([vae-tick,backward-vae,end-backward,end-tick])
            assert stats['wrist_max']==stats['untouched_max']==0.
        rows=[None]*world
        dist.all_gather_object(rows,dict(rank=rank,gpu=name,seconds=measured,
            memory_GiB=torch.cuda.max_memory_allocated(rank)/2**30))
        if rank==0:
            elapsed=float(np.max([row['seconds'][-1][-1] for row in rows]))
            write_json('mlp_ready.json',dict(ready=True,world=world,per_device_batch=8,global_batch=32,
                       engineering_only=True,optimizer_updates=0,warm_step_seconds=elapsed,ranks=rows),out)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    test(p.parse_args().out.resolve())
