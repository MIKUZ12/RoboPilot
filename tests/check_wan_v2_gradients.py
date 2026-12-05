"""Verify numerical gradients on identical stochastic inputs in joint and isolated graphs."""
import json
from pathlib import Path
import sys
import torch
from open_wam.models.common.flow_training import build_frame_aligned_action_flow_match_train_artifacts
from open_wam.models.common.flow_supervision import reduce_slot_aligned_action_flow_match_loss
from check_wan_v1_contract import video_artifact
from wan_v2_network import build,encode
from wan_v2_batch import Windows
from wan_v2_spatial import sample_video,video_fm


def run(out):
    torch.manual_seed(173);dev=torch.device('cuda');torch.use_deterministic_algorithms(True)
    cfg,pipe,video,action=build(out,dev)
    windows=Windows(out)
    views,c,gt,m,n,meta=windows.batch(windows.draw(1,0),cfg,dev)
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        anchor=encode(pipe,{k:a[:,:1].contiguous() for k,a in views.items()},dev)
        z=encode(pipe,views,dev)[:,:,1:];eps=torch.randn_like(z)
        s,t,noisy,vt=video_artifact(z,cfg.training)
        _,kv=sample_video(lambda x,time,capture: video(anchor,x,time,c,capture=capture),eps,prefix_only=True)
        aa=build_frame_aligned_action_flow_match_train_artifacts(gt,None,training_config=cfg.training,num_frames=4,action_per_frame=4)
        def vl():
            pred,_=video(anchor,noisy,t,c)
            return video_fm(pred,vt,s.training_weight(t.flatten()).reshape(8,4),m,n,torch.ones_like(m[...,:1]))[0]
        def al():
            pred=action(aa.noisy_actions,aa.slot_timesteps,c.state,kv)
            return reduce_slot_aligned_action_flow_match_loss(flow_pred=pred,targets=aa.targets,timesteps=aa.slot_timesteps,
                                                             scheduler=aa.scheduler,action_mask=None)
        vp={k:p for k,p in video.named_parameters() if p.requires_grad}
        ap=dict(action.named_parameters())
        vl().backward()
        assert all(p.grad is None for p in ap.values())
        vg={k:p.grad.detach().cpu() for k,p in vp.items() if p.grad is not None}
        video.zero_grad(set_to_none=True);al().backward()
        assert all(p.grad is None for p in vp.values())
        ag={k:p.grad.detach().cpu() for k,p in ap.items() if p.grad is not None}
        action.zero_grad(set_to_none=True)
        (vl()+al()).backward()
        def compare(params,reference):
            maxdiff=0.
            for k,p in params.items():
                if k not in reference:
                    assert p.grad is None;continue
                observed=p.grad.detach().cpu()
                torch.testing.assert_close(observed,reference[k],atol=1e-5,rtol=1e-5)
                maxdiff=max(maxdiff,float((observed-reference[k]).abs().max()))
            return maxdiff
        data=dict(video_grad_max_abs=compare(vp,vg),action_grad_max_abs=compare(ap,ag),
                  action_param_count=sum(p.numel() for p in ap.values()),
                  unused_action=[k for k in ap if k not in ag],unused_video=[k for k in vp if k not in vg],
                  nonzero_video=sum(bool(g.any()) for g in vg.values()),nonzero_action=sum(bool(g.any()) for g in ag.values()),
                  action_to_video_grads=0,video_to_action_grads=0,meta=meta)
        (out/'gradient_matrix.json').write_text(json.dumps(data,indent=2))
        assert not data['unused_action'] and not data['unused_video']
if __name__=='__main__':run(Path(sys.argv[1]))
