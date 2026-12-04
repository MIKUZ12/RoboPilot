"""Bounded trajectory-conditioning experiment; checkpoint only the new trainable tensors."""
import argparse
from dataclasses import replace
import json
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.utils import parametrize
from open_wam.evals.libero_policy_runtime import load_libero_policy_runtime
from open_wam.models.common.flow_supervision import masked_video_flow_match_loss
from open_wam.models.policy_variants import PolicyTrainBatch
from test_vta_trajectory_injector import TrajectoryInjector, inject
from run_vta_val_baseline import producer_options
from vta_tracks_data import OUT, Tracks, VIEWS
from finetune_asymmetric_libero_idm import VideoProjectionLoRA


def gaussian(uv,device):
    centers=(torch.as_tensor(uv,device=device,dtype=torch.float32).reshape(4,4,2)+.5)/16-.5
    axis=torch.arange(8,device=device)
    y,x=torch.meshgrid(axis,axis,indexing="ij")
    d2=(torch.stack((x,y),-1)-centers[:,:,None,None]).square().sum(-1)
    # Normalizing in log space keeps even off-screen centers finite.
    heat=torch.exp(-(d2-d2.amin(dim=(-2,-1),keepdim=True))/(2*.875**2))
    return heat.transpose(0,1)[None].contiguous()


def adapters(pipe):
    layers=torch.nn.ModuleList()
    for layer in pipe.policy_variant.packed_block_stack.packed_blocks:
        for name in ("to_q","to_v"):
            linear=getattr(layer.video_block.attn1,name)
            adapter=VideoProjectionLoRA(linear.weight,16)
            parametrize.register_parametrization(linear,"weight",adapter)
            layers.append(adapter)
    assert len(layers)==60
    return layers


def one_loss(rt,mod,db,case,text,encoded_path=None,verify=False):
    src,task,ep,t,h,drop=case
    pipe=rt.pipeline; dev=rt.runtime_device
    with torch.no_grad():
        saved=None
        if encoded_path is not None and encoded_path.is_file():
            saved=torch.load(encoded_path,map_location="cpu",weights_only=True)
            assert tuple(saved['case'])==tuple(case)
        if saved is None or verify:
            q,acts,views=db.clip(src,task,ep,t-h,h+16)
            cb=pipe.canonicalize({n:torch.from_numpy(views[k]) for n,k in zip(rt.config.data.camera_names,VIEWS,strict=True)})
            assets=pipe.visual_tower.frontend.reference_assets
            z=assets.encode_video(cb.video.to(dev),placements=cb.placements,reset_cache=True).detach().clone()
            if saved is not None:
                assert torch.equal(z.cpu(),saved['z']) and np.array_equal(q,saved['q'].numpy()) and np.array_equal(acts,saved['a'].numpy())
                print("CPU VAE cache parity",case,flush=True)
        else:
            z=saved['z'].to(dev);q=saved['q'].numpy();acts=saved['a'].numpy()
        uv=db.uv(task,q[-16:,:3])
        heat=gaussian(uv,dev)
        if drop:heat.zero_()
        # Wan's causal first latent is the encoding of the first observation alone.
        i0=z[:,:,:1]
    n=h//4+4
    meta=dict(sampled_chunk_size=4,sampled_window_size=30,history_frames=max(1,h//4),chunk_origin_frame=0)
    if h:meta.update(loss_frame_start=h//4,loss_frame_end=n)
    states=torch.from_numpy(q).to(dev); acts=torch.from_numpy(acts).to(dev)[None]
    b=PolicyTrainBatch(actions=acts,action_mask=torch.ones_like(acts),state=states[None,:1],
        extra=dict(metadata=meta,condition_latents=i0,task_text=("",),proprio_context_frames=states[:-1:4][None]))
    with inject(mod,heat,pipe.visual_tower) as calls,torch.autocast("cuda",dtype=torch.bfloat16):
        o=pipe.forward_train_from_latents(z[:,:,1:],b,text_context=text)
        art=o.policy_output.decoder_artifacts.payload.video
        mask=art.future_loss_mask.flatten()
        assert calls['calls']==1 and mask.tolist()==[0.]*(1+h//4)+[1.]*4
        return masked_video_flow_match_loss(flow_pred=art.flow_pred,targets=art.targets,timesteps=art.timesteps,
                                          scheduler=art.scheduler,future_loss_mask=art.future_loss_mask)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",type=int,choices=(1,2),required=True)
    parser.add_argument("--from-step",type=int,default=0)
    args=parser.parse_args();stage=args.stage
    assert (OUT/'panel.json').is_file()
    rank=int(os.environ["LOCAL_RANK"]);torch.cuda.set_device(rank)
    dist.init_process_group("nccl");assert dist.get_world_size()==2
    dev=f"cuda:{rank}";opts=replace(producer_options(),set_overrides=("inference.guidance_scale=1.0","training.enabled_objectives=[latent]"),
                runtime_device=dev,action_device=dev,frontend_device=dev,decode_device=dev)
    rt=load_libero_policy_runtime(opts);pipe=rt.pipeline
    pipe.requires_grad_(False).eval()
    torch.manual_seed(733)
    mod=TrajectoryInjector().to(dev)
    lora=adapters(pipe) if stage==2 else torch.nn.ModuleList()
    allowed={id(p) for p in lora.parameters()}
    assert {id(p) for p in pipe.parameters() if p.requires_grad}==allowed
    assert sum(p.numel() for p in mod.parameters())==2768
    folder=OUT/f'stage{stage}';folder.mkdir(exist_ok=True)
    if stage==2:
        gate=json.loads((OUT/"stage1/decision.json").read_text())
        assert gate['next']=='stage2'
        mod.load_state_dict(torch.load(OUT/f"stage1/step{gate['step']}.pt",map_location="cpu",weights_only=True)['injector'])
    groups=[dict(params=list(mod.parameters()),lr=.0004 if stage==1 else .0001)]
    if stage==2:groups.append(dict(params=list(lora.parameters()),lr=.00003))
    optim=torch.optim.AdamW(groups,weight_decay=.01)
    params=[p for g in groups for p in g['params']]
    if args.from_step:
        saved=torch.load(folder/f'step{args.from_step}.pt',weights_only=True,map_location=dev)
        mod.load_state_dict(saved['injector']);lora.load_state_dict(saved['lora']);optim.load_state_dict(saved['optimizer'])
    assets=pipe.visual_tower.frontend.reference_assets
    with torch.no_grad():
        text=assets.encode_text(("",),device=torch.device(dev),dtype=torch.bfloat16).detach().clone()
    db=Tracks();start=time.monotonic()
    logged_seconds=0.
    if args.from_step:
        previous=[json.loads(line) for line in (folder/"train.jsonl").read_text().splitlines()]
        assert previous[-1]['step']==args.from_step
        logged_seconds=previous[-1]['seconds']
    if rank==0:
        print("TRAIN",stage,[(sum(p.numel() for p in g['params']),g['lr']) for g in groups],flush=True)
    for step in range(args.from_step+1,(600 if stage==1 else 800)+1):
        slot=(step-1)*2+rank;case=db.train_case(slot,stage)
        torch.manual_seed(17300+stage*10000+step*2+rank)
        optim.zero_grad(set_to_none=True)
        loss=one_loss(rt,mod,db,case,text,folder/'encoded_train'/f'{slot}.pt',verify=step==args.from_step+1);loss.backward()
        grads=[p.grad for p in params]
        assert all(g is not None for g in grads)
        flat=torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat);flat.mul_(.5)
        assert torch.isfinite(flat).all() and torch.isfinite(loss)
        norm=flat.norm()
        if step==1:assert norm>0
        for g,v in zip(grads,flat.split([g.numel() for g in grads]),strict=True):g.copy_(v.view_as(g))
        torch.nn.utils.clip_grad_norm_(params,1.)
        optim.step()
        val=loss.detach().clone();dist.all_reduce(val)
        if rank==0:
            with (folder/"train.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=step,loss=float(val)/2,grad=float(norm),seconds=logged_seconds+time.monotonic()-start,
                    samples=[db.train_case((step-1)*2+i,stage) for i in range(2)],peak_GiB=torch.cuda.max_memory_allocated()/2**30))+"\n")
            if step%100==0:
                target=folder/f"step{step}.pt";tmp=target.with_suffix(".tmp")
                torch.save(dict(step=step,stage=stage,injector=mod.state_dict(),lora=lora.state_dict(),optimizer=optim.state_dict()),tmp)
                tmp.replace(target)
            if step%25==0 or step==1:print("STEP",stage,step,float(val)/2,time.monotonic()-start,flush=True)
    db.close();dist.destroy_process_group()


if __name__=="__main__":
    main()
