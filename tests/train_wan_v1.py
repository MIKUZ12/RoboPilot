"""V1 global 16+16 FM. Rank-local microbatches always have one sample per objective."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from check_wan_v1_contract import action_artifacts,action_loss,norm,video_artifact,video_loss
from wan_v1_network import WAM
from wan_v1_windows import Windows,batch


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


class TwoObjectives(nn.Module):
    """DDP owns every optimizer tensor once. Immutable bases already agree by strict load."""
    def __init__(self,model):
        super().__init__()
        object.__setattr__(self,"model",model)
        self.adapters=nn.ParameterList(p for p in model.parameters() if p.requires_grad)

    def forward(self,vrow,arow):
        m=self.model
        z,_,_,vc,vmeta=batch(m,[vrow])
        anchor,_,_,_,_=batch(m,[vrow],anchor_only=True)
        z=torch.cat((anchor,z[:,:,1:]),dim=2)
        cfg=m.config.training
        art=video_artifact(z[:,:,1:],cfg)
        lv=video_loss(m,z,vc,art)
        az,q,gt,ac,ameta=batch(m,[arow],anchor_only=True)
        aa=action_artifacts(gt,None,training_config=cfg,num_frames=4,action_per_frame=4)
        eps=torch.randn((1,48,4,8,16),device=q.device,dtype=az.dtype)
        la=action_loss(m,az,eps,ac,q,aa)
        vmeta[0].update(video_sigma=art[0].sigma_for_timesteps(art[1]).flatten().tolist(),
                        timestep_weight=art[0].training_weight(art[1].flatten()).tolist())
        ameta[0].update(video_sigma=[1.]*4,action_sigma=aa.scheduler.sigma_for_timesteps(aa.frame_timesteps).flatten().tolist())
        return lv,la,vmeta+ameta


def lr_factor(step):
    if step<=100:
        return step/100
    return .1+.45*(1+math.cos(math.pi*(step-100)/1900))


def run(out,check_only):
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",timeout=timedelta(minutes=30))
    assert dist.get_world_size()==4
    directory=out/("resource" if check_only else "formal")/f"rank{rank}"
    directory.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(173)
    m=WAM(torch.device("cuda",rank),directory)
    groups=m.groups()
    windows=Windows(out)
    wrapper=DistributedDataParallel(TwoObjectives(m),device_ids=[rank],broadcast_buffers=False,
                                    gradient_as_bucket_view=True)
    opt=torch.optim.AdamW([dict(name=k,params=params,lr=lr,peak=lr) for (k,params),lr in
                                  zip(groups.items(),(1e-4,3e-5,3e-5),strict=True)],weight_decay=.01)
    assert set(map(id,(p for group in opt.param_groups for p in group["params"])))==set(map(id,wrapper.module.adapters))
    if not check_only:
        assert (out/"resource"/"pass.json").is_file() and (out/"smoke02"/"engineering.json").is_file()
    config=dict(seed=173,steps=2000,world_size=4,device=str(torch.cuda.get_device_name(rank)),
                per_rank_microbatch=dict(video=1,action=1),accumulation=4,global_batch=32,
                examples_per_update=dict(video=16,action=16,cf=20,expert=12),video_shift=5,action_shift=1,
                dtype="bf16 autocast",lambda_action=1,clip_side=1,weight_decay=.01,warmup=100,cosine_floor=.1,
                lr=[(g["name"],g["peak"]) for g in opt.param_groups],cfg=1,rh=16,history="single real anchor",
                grad_groups={k:sum(p.numel() for p in v) for k,v in groups.items()},
                continuation="first formal budget ends at 2000; further extension requires a separate decision",
                sources=(out/"checkpoint_sha256.txt").read_text(),code_version=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*wan_v1*.py")})
    write(directory/"resolved.json",config)
    if not check_only and rank==0:
        from evaluate_wan_v1 import train_probe
        from qualify_wan_v1 import qualify
        contract=qualify(m,out,windows)
        train_probe(m,out,0)
        write(out/"engineering_pass.json",contract)
    dist.barrier()
    start=time.perf_counter()
    with (directory/"updates.jsonl").open("x",buffering=1) as log:
        for step in range(1,2 if check_only else 2001):
            begin=time.perf_counter()
            data=windows.draw(step,rank)
            torch.manual_seed(173+step*4+rank)
            for g in opt.param_groups:
                g["lr"]=g["peak"]*lr_factor(step)
            loss_v=loss_a=0.
            meta=[]
            opt.zero_grad(set_to_none=True)
            for micro in range(4):
                with wrapper.no_sync() if micro<3 else nullcontext():
                    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                        lv,la,rows=wrapper(data[micro],data[4+micro])
                    ((lv+la)/4).backward()
                loss_v+=float(lv.detach())/4
                loss_a+=float(la.detach())/4
                meta+=rows
            grads={name:norm(g) for name,g in groups.items()}
            by_condition={k:norm(heads.parameters()) for k,heads in m.inject.outputs.items()}
            clips=[float(torch.nn.utils.clip_grad_norm_(g,1.,error_if_nonfinite=True)) for g in
                         (groups["video_lora"]+groups["injectors"],groups["action"])]
            assert all(math.isfinite(v) for v in (loss_v,loss_a,*clips))
            opt.step()
            torch.cuda.synchronize()
            log.write(json.dumps(dict(step=step,loss_v=loss_v,loss_a=loss_a,grads=grads,condition_output_grad=by_condition,clips=clips,
                                      lr=[g["lr"] for g in opt.param_groups],samples=meta,
                                      elapsed=time.perf_counter()-start,step_seconds=time.perf_counter()-begin,
                                      peak_gib=torch.cuda.max_memory_allocated()/2**30),allow_nan=False)+"\n")
            if check_only:
                evidence=dict(rank=rank,local_sources=dict(Counter(r["source"] for r in meta)),side=dict(Counter(r["side"] for r in meta)),
                              clip=clips,grad=grads,seconds=time.perf_counter()-begin,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                              checksum=sum(float(p.detach().flatten()[0]) for p in wrapper.module.adapters))
                all_ranks=[None]*4
                dist.all_gather_object(all_ranks,evidence)
                assert len({r["checksum"] for r in all_ranks})==1
                assert all(r["local_sources"]=={"cf":5,"expert":3} and r["side"]=={"action":4,"video":4} for r in all_ranks)
                assert all(v>0 for v in grads.values())
                if rank==0:
                    write(out/"resource"/"pass.json",all_ranks)
            elif step%500==0:
                if rank==0:
                    path=out/f"step_{step:04}.pt"
                    assert not path.exists()
                    tmp=path.with_suffix(".incomplete")
                    torch.save(dict(step=step,model={k:p.detach().cpu() for k,p in m.named_parameters() if p.requires_grad},
                                    optimizer=opt.state_dict(),config=config,sampler=dict(next_step=step+1,seed=173)),tmp)
                    os.link(tmp,path)
                    tmp.unlink()
                    if step in (500,1000,2000):
                        train_probe(m,out,step)
                dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    run(args.out,args.check_only)
