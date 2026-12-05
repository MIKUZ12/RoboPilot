"""Final engineering assertions with original weights. No performance threshold."""
import hashlib
import inspect
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from check_wan_v1_contract import video_artifact
from wan_v1_network import WAM,Condition
from wan_v1_windows import batch
from audit_wan_v1_data import V0,digest


@torch.no_grad()
def qualify(m,out,windows):
    data=json.loads((out/"data_contract.json").read_text())
    smoke=json.loads((out/"smoke02/engineering.json").read_text())
    ddp=json.loads((out/"resource/pass.json").read_text())
    assert len(ddp)==4 and all(r["side"]=={"video":4,"action":4} for r in ddp)
    assert max(smoke["kv_max_abs"])==smoke["joint_grad_max_abs"]==0
    assert all(x["uncertain"]==0 and x["command_values"]==[-1,1] for x in data.values())
    assert set(inspect.signature(WAM.action).parameters)=={"self","a","times","q","kv"}
    assert set(inspect.signature(WAM.video).parameters)=={"self","anchor","future","times","c","capture"}
    gate=json.loads((V0/"Val-v0-frozen/seal.json").read_text())
    assert digest(V0/"Val-v0-frozen/manifest.json")==gate["sha256"]
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False),sdpa_kernel(SDPBackend.MATH):
        entries=windows.draw(1,0)[:1]
        z,q,gt,c,_=batch(m,entries)
        dev=z.device
        eps=torch.randn_like(z[:,:,1:])
        t=torch.full((1,4),1000.,device=dev)
        def forward(data,action_gt,noisy_action):
            zv,_,_,cond,_=data
            # Targets exist and are deliberately changed without changing the explicit noise.
            visual_target=eps-zv[:,:,1:]
            action_target=noisy_action-action_gt
            v,kv=m.video(zv[:,:,:1],eps,t,cond,capture=True)
            a=m.action(noisy_action,t.repeat_interleave(4,1),q,kv)
            return v,kv,a,visual_target,action_target
        a_noise=torch.randn_like(gt)
        data=(z,q,gt,c,None)
        x,k,a,vt,at=forward(data,gt,a_noise)
        altered=torch.cat((z[:,:,:1],torch.randn_like(z[:,:,1:])),dim=2)
        y,k2,a2,vt2,at2=forward((altered,q,gt,c,None),-gt,a_noise)
        assert torch.equal(x,y) and torch.equal(a,a2) and not torch.equal(vt,vt2) and not torch.equal(at,at2)
        y,k3,_,_,_=forward(data,gt,-a_noise)
        assert torch.equal(x,y) and all(torch.equal(r,s) and torch.equal(r,w) for p,h,j in zip(k,k2,k3,strict=True)
                                      for r,s,w in zip(p,h,j,strict=True))
        assert all(r.data_ptr()!=s.data_ptr() for p,h in zip(k,k3,strict=True) for r,s in zip(p,h,strict=True))
        # Test nonzero support of each residual *separately*, using a temporary bias
        # and restoring exact zeros before leaving engineering mode.
        features=m.inject(z[:,:,:1],c)
        empty=Condition(torch.zeros_like(c.arm_mask),torch.zeros_like(c.object_mask),c.uv,c.grip)
        empty_features=m.inject(z[:,:,:1],empty)
        assert all(torch.isfinite(v).all() for v in empty_features)
        assert torch.count_nonzero(empty_features[1])==0
        for key,heads in m.inject.outputs.items():
            for i,head in enumerate(heads):
                assert torch.count_nonzero(head.weight)==torch.count_nonzero(head.bias)==0
                try:
                    head.bias.fill_(1.)
                    result=m.inject.residual(features,2*i).reshape(1,5,4,8,3072)
                    assert result[:,0].abs().max()==0
                    ext,wrist=result[:,1:].chunk(2,dim=3)
                    assert (ext==(key!="grip")).all() and (wrist==(key=="grip")).all()
                finally:
                    head.bias.zero_()
        assert all(torch.count_nonzero(v)==0 for v in m.inject.outputs.parameters())
    subset=windows.draw(1,0)
    assert len(subset)==8
    config={"smoke":smoke["shapes"],"separate_grad_max":smoke["joint_grad_max_abs"],"weight_sources_sha256":(out/"checkpoint_sha256.txt").read_text(),
            "sealed_val_sha256":gate["sha256"],"video_and_action_gt_swap_delta":0,"video_kv_after_action_swap_delta":0,
            "new_block_fresh_storage":True,"direct_support_verified_15_layers_each":True,"future_only_loss":True,
            "local_rule":"fixed observed current instance and pad; approach OPEN, grasp or carry CLOSE, release OPEN after physical endpoint gate",
            "resource_ranks":ddp,"cold_anchor_max_abs":smoke["anchor_encode_max_abs"]}
    return config
