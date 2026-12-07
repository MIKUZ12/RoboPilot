"""Eight-rank formal V2 training. Both FM objectives consume the same eight windows per rank."""
import argparse
import json
import math
import os
from datetime import timedelta
from pathlib import Path
import time
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict,StateDictOptions
from open_wam.models.common.flow_training import build_frame_aligned_action_flow_match_train_artifacts
from open_wam.models.common.flow_supervision import reduce_slot_aligned_action_flow_match_loss
from open_wam.models.common.flow_inference import build_action_flow_match_inference_scheduler
from check_wan_v1_contract import video_artifact
from wan_v2_network import build,encode
from wan_v2_event_batch import build_windows
from wan_v2_spatial import sample_video,video_fm,Intent


def lr_scale(step,warmup,total_steps):
    if step<=warmup:return step/warmup
    progress=(min(step,total_steps)-warmup)/(total_steps-warmup)
    return .1+.45*(1+math.cos(math.pi*progress))


def checkpoint_at(root,step,video,action,ov,oa,sv,sa):
    rank=dist.get_rank()
    tmp=root/f'step_{step:04d}.partial'
    final=root/f'step_{step:04d}'
    if final.exists() or tmp.exists() and rank==0:raise FileExistsError(str(final))
    if rank==0:tmp.mkdir()
    dist.barrier()
    ms,opt=get_state_dict(action,oa,options=StateDictOptions(full_state_dict=False,cpu_offload=True))
    dcp.save({'action':ms,'optimizer':opt},checkpoint_id=tmp/'action')
    if rank==0:
        torch.save(dict(video={n:p.detach().cpu() for n,p in video.module.named_parameters() if p.requires_grad},
                        optimizer=ov.state_dict(),video_scheduler=sv.state_dict(),action_scheduler=sa.state_dict(),
                        step=step),tmp/'video.pt')
    torch.save(dict(cuda=torch.cuda.get_rng_state(),cpu=torch.random.get_rng_state()),tmp/f'rng_{rank}.pt')
    dist.barrier()
    if rank==0:tmp.rename(final)
    dist.barrier()


@torch.no_grad()
def probe(video,action,cfg,pipe,pool,device):
    # Keep policy inputs, video noise and action noise fixed across ranks and checkpoints.
    windows=pool.draw(11,0);views,c,gt,motion,near,meta=pool.batch(windows,cfg,device)
    anchor=encode(pipe,{k:x[:,:1].contiguous() for k,x in views.items()},device)
    gen=torch.Generator(device=device).manual_seed(173)
    z=torch.randn((8,48,4,8,16),device=device,dtype=anchor.dtype,generator=gen)
    eps=torch.randn((8,16,7),device=device,generator=gen)
    def kv(condition):
        return sample_video(lambda x,t,capture:video.module(anchor,x,t,condition,capture=capture),z,prefix_only=True)[1]
    def decode(cache):
        ac=build_action_flow_match_inference_scheduler(training_config=cfg.training,inference_config=cfg.inference)
        a=eps.clone()
        for t in ac.timesteps:
            a=ac.step(action(a,t.to(device).expand(8,16),c.state,cache),t,a)
        return a.float()
    base=kv(c);orig=decode(base);results={}
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(173)
        future=encode(pipe,views,device)[:,:,1:]
        s,t,noisy,target=video_artifact(future,cfg.training)
        flow,_=video.module(anchor,noisy,t,c)
        lv,regions=video_fm(flow,target,s.training_weight(t.flatten()).reshape(8,4),motion,near,
                            torch.ones_like(motion[...,:1]))
        art=build_frame_aligned_action_flow_match_train_artifacts(gt,None,training_config=cfg.training,num_frames=4,action_per_frame=4)
        action_v=action(art.noisy_actions,art.slot_timesteps,c.state,base)
        la=reduce_slot_aligned_action_flow_match_loss(flow_pred=action_v,targets=art.targets,timesteps=art.slot_timesteps,
                                                     scheduler=art.scheduler,action_mask=None)
        results['fixed_fm']=dict(weighted=float(lv),action=float(la),
                                 regions={k:[float(x) for x in val] if isinstance(val,tuple) else float(val) for k,val in regions.items()})
    for name in ('MOVE','GRIP'):
        alt=Intent(**vars(c))
        if name=='MOVE':
            alt.path=c.path.clone()
            alt.path[:,1:,0]=(alt.path[:,1:,0]+.03*torch.sin(torch.linspace(0,math.pi,31,device=device))).clamp(0,1)
            # Recompute ordered path geometry after the spatial perturbation.
            from wan_v2_spatial import path_features
            import numpy as np
            alt.path=torch.tensor(np.stack([path_features(x[:,:2].cpu().numpy()*127) for x in alt.path]),device=device)
        else:alt.grip=c.grip.flip(1)
        swaps=kv(alt);pred=decode(swaps)
        delta=sum((x.float()-y.float()).square().sum() for layer,other in zip(base,swaps) for x,y in zip(layer,other))
        denom=sum(x.float().square().sum() for layer in base for x in layer)
        results[name]=dict(relative_kv=float((delta/denom.clamp_min(1e-15)).sqrt()),motion_delta=(pred-orig)[:,:,:3].mean(1).tolist(),
                           grip_delta=(pred-orig)[:,:,-1].mean(1).tolist(),base_grip=orig[:,:,-1].tolist(),
                           altered_grip=pred[:,:,-1].tolist())
    return dict(meta=meta,results=results)


def run(out):
    plan=json.loads((out/'candidate_config.json').read_text())
    steps=plan['steps'];probe_steps=set(plan['probe_steps'])
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=45))
    torch.manual_seed(173);cfg,pipe,v,a=build(out,dev)
    if rank==0 and plan.get('event_release'):
        from hashlib import sha256
        signatures={}
        for name,module in [('video',v),('action',a)]:
            proof=sha256()
            for key,p in module.named_parameters():
                proof.update(f'{key}:{tuple(p.shape)}:{p.dtype}'.encode())
                proof.update(p.detach().reshape(-1)[:32].float().cpu().numpy().tobytes())
            signatures[name]=proof.hexdigest()
        signatures['seed']=173
        signatures['formal_start_step']=0
        (out/'initialization_signature.json').write_text(json.dumps(signatures,indent=2)+'\n')
    dv=DDP(v,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=False,gradient_as_bucket_view=True)
    fa=FSDP(a,device_id=dev,use_orig_params=True,sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=None))
    ip=list(v.intent.parameters());lp=[p for n,p in v.named_parameters() if p.requires_grad and not n.startswith('intent.')]
    ov=torch.optim.AdamW([dict(params=ip,lr=1e-4),dict(params=lp,lr=3e-5)],weight_decay=.01,fused=True)
    oa=torch.optim.AdamW(fa.parameters(),lr=1e-4,weight_decay=.01,fused=True)
    sv=torch.optim.lr_scheduler.LambdaLR(ov,lambda i:lr_scale(i+1,plan['warmup']['video'],steps))
    sa=torch.optim.lr_scheduler.LambdaLR(oa,lambda i:lr_scale(i+1,plan['warmup']['action'],steps))
    samples=build_windows(out)
    root=out/'training'
    if rank==0:root.mkdir()
    dist.barrier()
    with (root/f'rank_{rank}.jsonl').open('x',buffering=1) as log:
        for step in range(steps+1):
            if step:
                start=time.monotonic();torch.cuda.reset_peak_memory_stats()
                torch.manual_seed(173+world*step+rank)
                views,c,gt,m,n,meta=samples.batch(samples.draw(step,rank),cfg,dev)
                ov.zero_grad(set_to_none=True);oa.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    anchor=encode(pipe,{k:x[:,:1].contiguous() for k,x in views.items()},dev)
                    z=encode(pipe,views,dev)[:,:,1:];s,t,noisy,target=video_artifact(z,cfg.training)
                    flow,_=dv(anchor,noisy,t,c)
                    weight=s.training_weight(t.flatten()).reshape(8,4)
                    loss,mets=video_fm(flow,target,weight,m,n,torch.ones_like(m[...,:1]))
                loss.backward();lv=float(loss.detach());gv=torch.nn.utils.clip_grad_norm_(ip+lp,1.,error_if_nonfinite=True)
                del loss,flow,noisy,target
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    _,cache=sample_video(lambda x,time,capture:dv.module(anchor,x,time,c,capture=capture),
                                         torch.randn_like(z),prefix_only=True)
                    art=build_frame_aligned_action_flow_match_train_artifacts(gt,None,training_config=cfg.training,num_frames=4,action_per_frame=4)
                    r=fa(art.noisy_actions,art.slot_timesteps,c.state,cache)
                    la=reduce_slot_aligned_action_flow_match_loss(flow_pred=r,targets=art.targets,timesteps=art.slot_timesteps,scheduler=art.scheduler,action_mask=None)
                la.backward();ga=fa.clip_grad_norm_(1.);assert torch.isfinite(ga) and torch.isfinite(la) and math.isfinite(lv)
                lrs=sv.get_last_lr()+sa.get_last_lr()
                ov.step();oa.step();sv.step();sa.step()
                torch.cuda.synchronize()
                print(json.dumps(dict(step=step,weighted=lv,action=float(la),grad_video=float(gv),grad_action=float(ga),
                    region={k:[float(x) for x in val] if isinstance(val,tuple) else float(val) for k,val in mets.items()},
                    video_sigma=s.sigma_for_timesteps(t).tolist(),action_sigma=art.scheduler.sigma_for_timesteps(art.frame_timesteps).tolist(),
                    lr=lrs,peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start,meta=meta)),file=log)
                del cache,r,la,z
            if step in probe_steps:
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):result=probe(dv,fa,cfg,pipe,samples,dev)
                if rank==0:(root/f'probe_{step:04d}.json').write_text(json.dumps(result))
            if step and (step%plan['checkpoint_period']==0 or step==steps):checkpoint_at(root,step,dv,fa,ov,oa,sv,sa)
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
