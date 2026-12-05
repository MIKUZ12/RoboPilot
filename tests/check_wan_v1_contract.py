"""Engineering-only checks on real, allowlisted Train samples. Discard the smoke update."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from open_wam.models.common.flow_schedule import FlowMatchScheduler
from open_wam.models.common.flow_training import build_frame_aligned_action_flow_match_train_artifacts as action_artifacts
from open_wam.models.common.flow_supervision import masked_video_flow_match_loss,reduce_slot_aligned_action_flow_match_loss
from wan_v1_network import WAM
from wan_v1_windows import Windows,batch


def video_artifact(z,cfg):
    s=FlowMatchScheduler(shift=cfg.video_sigma_shift,num_train_timesteps=cfg.video_num_train_timesteps,sigma_min=0.,extra_one_step=True)
    s.set_timesteps(s.num_train_timesteps,training=True)
    from open_wam.models.common.flow_schedule import sample_timestep_id
    ids=sample_timestep_id(len(z),sample_shape=(4,),num_train_timesteps=s.num_train_timesteps,device=z.device)
    t=s.timesteps.to(z.device)[ids]
    noise=torch.randn_like(z)
    return s,t,s.add_noise(z,noise,t),s.training_target(z,noise,t)


def video_loss(m,z,c,art):
    s,t,noisy,target=art
    flow,_=m.video(z[:,:,:1],noisy,t,c)
    return masked_video_flow_match_loss(flow_pred=flow,targets=target,timesteps=t,scheduler=s,
                                         future_loss_mask=z.new_ones(len(z),1,4,1,1))


def action_loss(m,anchor,eps,c,q,art):
    with torch.no_grad():
        _,kv=m.video(anchor,eps,eps.new_full((len(q),4),1000,dtype=torch.float32),c,capture=True)
    flow=m.action(art.noisy_actions,art.slot_timesteps,q,kv)
    return reduce_slot_aligned_action_flow_match_loss(flow_pred=flow,targets=art.targets,timesteps=art.slot_timesteps,
                                                        scheduler=art.scheduler,action_mask=None)


def norm(params):
    grads=[p.grad.float().norm() for p in params if p.grad is not None]
    return float(torch.stack(grads).norm()) if grads else 0.


def check(out):
    torch.manual_seed(173)
    m=WAM(torch.device("cuda"),out)
    windows=Windows(out.parent)
    entries=windows.draw(1,0)
    entries=[next(e for e in entries if e[0]["source"]==source and e[2]["category"]>=0) for source in ("cf","expert")]
    groups=m.groups()
    names={n:p for n,p in m.named_parameters() if p.requires_grad}
    v=groups["injectors"]+groups["video_lora"]
    a=groups["action"]
    assert set(map(id,v)).isdisjoint(map(id,a)) and set(map(id,v+a))==set(map(id,names.values()))
    # Every smoke weight is process-local. Original checkpoints are read-only.
    opts=[torch.optim.AdamW(g,lr=1e-4) for g in (v,a)]
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False), sdpa_kernel(SDPBackend.MATH):
        z,q,gt,c,meta=batch(m,entries)
        anchor,*_=batch(m,entries,anchor_only=True)
        gap=(anchor-z[:,:,:1]).abs().max().item()
        # Cold encoding can use a different CUDA kernel for a one-frame tensor.
        # Use the independent real anchor in both routes, including training.
        z=torch.cat((anchor,z[:,:,1:]),dim=2)
        vs,acs=m.schedulers()
        cfg=m.config.training
        assert (float(vs.sigmas[0]),float(vs.timesteps[0]),len(vs.timesteps),len(acs.timesteps))==(1.,1000.,20,20)
        art=video_artifact(z[:,:,1:],cfg)
        aa=action_artifacts(gt,None,training_config=cfg,num_frames=4,action_per_frame=4)
        eps=torch.randn_like(z[:,:,1:])
        first=vs.timesteps[0].to(q.device).expand(len(q),4)
        evidence=dict(samples=meta,shapes=dict(latent=list(z.shape),q=list(q.shape),action=list(gt.shape),
                 masks=list(c.arm_mask.shape),uv=list(c.uv.shape),grip=list(c.grip.shape)),
                 group_counts={k:sum(p.numel() for p in g) for k,g in groups.items()},
                 anchor_encode_max_abs=gap,first_sigma=float(vs.sigmas[0]),first_timestep=float(first[0,0]),
                 first_native_weight=float(art[0].training_weight(first[0,:1])))
        with torch.no_grad():
            feats=m.inject(anchor,c)
            assert all(m.inject.residual(feats,i).abs().max()==0 for i in range(0,30,2))
            x,kv=m.video(anchor,eps,first,c,capture=True)
            x0,k0=m.video(anchor,eps,first,None,capture=True)
            assert torch.equal(x,x0)
            _,_,ki=m.sample(anchor,eps,torch.randn_like(gt),c,q)
            evidence["kv_max_abs"]=[max(float((r-s).abs().max()) for r,s in zip(pair,other,strict=True))
                                     for pair,other in zip(kv,ki,strict=True)]
            assert len(kv)==30 and max(evidence["kv_max_abs"])==0
            assert all(torch.equal(x,y) for p,o in zip(kv,k0,strict=True) for x,y in zip(p,o,strict=True))
        del kv,k0,ki
        original={k:p.detach().cpu().clone() for k,p in names.items()}
        frozen={k:p._version for k,p in m.named_parameters() if not p.requires_grad}
        lv=video_loss(m,z,c,art)
        lv.backward()
        assert all(p.grad is None for p in a) and norm(v)>0
        vg={k:p.grad.detach().clone() for k,p in names.items() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        la=action_loss(m,anchor,eps,c,q,aa)
        la.backward()
        assert all(p.grad is None for p in v) and norm(a)>0
        ag={k:p.grad.detach().clone() for k,p in names.items() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        (video_loss(m,z,c,art)+action_loss(m,anchor,eps,c,q,aa)).backward()
        errors={}
        for key,grad in (vg|ag).items():
            actual=names[key].grad
            torch.testing.assert_close(actual,grad,rtol=1e-5,atol=1e-6)
            errors[key]=float((actual-grad).abs().max())
        evidence.update(loss_v=float(lv.detach()),loss_a=float(la.detach()),joint_grad_max_abs=max(errors.values()),
                        gradient_support={"video_to_action":0,"action_to_video":0},gradient_norm={k:norm(g) for k,g in groups.items()})
        assert all(norm(m.inject.outputs[k].parameters())>0 for k in ("motion","object","grip"))
        for opt,g in zip(opts,(v,a),strict=True):
            torch.nn.utils.clip_grad_norm_(g,1.,error_if_nonfinite=True)
            opt.step()
        evidence["updated"]=[k for k,p in names.items() if not torch.equal(p.detach().cpu(),original[k])]
        assert all(frozen[k]==p._version for k,p in m.named_parameters() if k in frozen)
        m.zero_grad(set_to_none=True)
        # New autocast context after updates is essential for fresh weight casts.
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False),sdpa_kernel(SDPBackend.MATH):
        (video_loss(m,z,c,art)+action_loss(m,anchor,eps,c,q,aa)).backward()
        g={k:norm(getattr(m.inject,k).parameters()) for k in ("appearance","motion","object","grip")}
        assert all(value>0 for value in g.values()),g
        evidence["post_update_upstream_norm"]=g
        evidence["peak_allocated_gib"]=torch.cuda.max_memory_allocated()/2**30
        evidence["elapsed_s"]=time.perf_counter()-start
        (out/"engineering.json").write_text(json.dumps(evidence,indent=2,allow_nan=False))
        print("Passed separate backward and cold first-KV checks",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False)
    start=time.perf_counter()
    check(args.out)
