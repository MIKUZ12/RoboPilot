"""Independent video DDP and action FSDP optimizer contract on three real Train batches."""
from datetime import timedelta
import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from open_wam.models.common.flow_training import build_frame_aligned_action_flow_match_train_artifacts
from open_wam.models.common.flow_supervision import reduce_slot_aligned_action_flow_match_loss
from check_wan_v1_contract import video_artifact
from wan_v2_network import build,encode
from wan_v2_batch import Windows
from wan_v2_spatial import sample_video,video_fm


def run(out,full):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world>=2
    torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    torch.manual_seed(173)
    cfg,pipe,v,a=build(out,device)
    dv=DDP(v,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=False,gradient_as_bucket_view=True)
    fa=FSDP(a,device_id=device,use_orig_params=True,
            sharding_strategy=ShardingStrategy.FULL_SHARD if full else ShardingStrategy.SHARD_GRAD_OP,
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=None))
    windows=Windows(out)
    ip=list(v.intent.parameters());lp=[p for n,p in v.named_parameters() if p.requires_grad and not n.startswith('intent.')]
    ov=torch.optim.AdamW([dict(params=ip,lr=1e-4/400),dict(params=lp,lr=3e-5/400)],weight_decay=.01,fused=True)
    oa=torch.optim.AdamW(fa.parameters(),lr=1e-4/1000,weight_decay=.01,fused=True)
    frozen_versions=[(p,p._version) for p in v.parameters() if not p.requires_grad]
    shard=out/f"smoke_{world}_{'full' if full else 'grad'}_r{rank}.jsonl"
    with shard.open('x',buffering=1) as log:
        for step in (1,2,3):
            start=time.monotonic();torch.cuda.reset_peak_memory_stats()
            ov.zero_grad(set_to_none=True);oa.zero_grad(set_to_none=True)
            torch.manual_seed(173+rank+step*world)
            views,c,gt,moving,near,meta=windows.batch(windows.draw(step,rank),cfg,device)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                anchor=encode(pipe,{k:obs[:,:1].contiguous() for k,obs in views.items()},device)
                z=encode(pipe,views,device)[:,:,1:]
                sch,t,n,target=video_artifact(z,cfg.training)
                flow,_=dv(anchor,n,t,c)
                lv,metrics=video_fm(flow,target,sch.training_weight(t.flatten()).reshape(8,4),moving,near,
                                    torch.ones_like(moving[...,:1],dtype=torch.bool))
            lv.backward()
            assert all(p.grad is None for p in fa.parameters())
            gv=torch.nn.utils.clip_grad_norm_(ip+lp,1.,error_if_nonfinite=True)
            del flow,lv,z,n,target
            vg=[(p.grad,p.grad._version) for p in ip+lp if p.grad is not None]
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                eps=torch.randn(8,48,4,8,16,device=device,dtype=anchor.dtype)
                _,kv=sample_video(lambda z,t,capture:dv.module(anchor,z,t,c,capture=capture),eps,prefix_only=True)
                art=build_frame_aligned_action_flow_match_train_artifacts(gt,None,training_config=cfg.training,num_frames=4,action_per_frame=4)
                r=fa(art.noisy_actions,art.slot_timesteps,c.state,kv)
                la=reduce_slot_aligned_action_flow_match_loss(flow_pred=r,targets=art.targets,timesteps=art.slot_timesteps,
                                                             scheduler=art.scheduler,action_mask=None)
            la.backward();ga=fa.clip_grad_norm_(1.)
            assert torch.isfinite(ga) and all(g._version==version for g,version in vg)
            assert all(p._version==version for p,version in frozen_versions)
            assert gv>0 and ga>0 and torch.isfinite(la)
            # Sample nonzero-gradient coordinates to verify real optimizer writes, not
            # just populated grad buffers. FSDP original parameters may be empty on a rank.
            snapshots={}
            for name,params in [('video',ip+lp),('action',list(fa.parameters()))]:
                for p in params:
                    if p.numel() and p.grad is not None:
                        probe=p.grad.detach().reshape(-1)[:4096]
                        idx=int(probe.abs().argmax())
                        if probe[idx].abs()>0:
                            snapshots[name]=(p,idx,float(p.detach().reshape(-1)[idx]))
                            break
            ov.step();oa.step();torch.cuda.synchronize()
            changed={name:abs(float(p.detach().reshape(-1)[i])-value) for name,(p,i,value) in snapshots.items()}
            verify=torch.tensor([changed.get('video',0.),changed.get('action',0.)],device=device)
            dist.all_reduce(verify,op=dist.ReduceOp.MAX)
            assert (verify>0).all(),verify
            report=dict(step=step,video_native=float(metrics['native'][0]/metrics['native'][1]),action_fm=float(la.detach()),
                        grad_video=float(gv),grad_action=float(ga),observed_update=verify.tolist(),video_optimizer_states=len(ov.state),
                        action_optimizer_states=len(oa.state),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                        seconds=time.monotonic()-start,world=world,device_batch=8,accumulation=1,meta=meta)
            print(json.dumps(report),file=log)
            del kv,r,la,vg
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);parser.add_argument('--full',action='store_true')
    args=parser.parse_args();run(args.out,args.full)
