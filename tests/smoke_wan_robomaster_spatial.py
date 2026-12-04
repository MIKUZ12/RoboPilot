"""Exact zero-init and real video-loss backward checks on a Train clip."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from eval_vta_tracks import observation
from idm_book_data import VIEWS, write_json
from open_wam.models.policy_variants.dual_expert import dual_stream_execution
from run_b1_mixed import frozen_consumer, load_producer
import run_vta_val_baseline as native
from train_vta_tracks import adapters
import vta_sibling_probe as sibling
from wan_robomaster_spatial import Motion, SpatialInjector, inject_spatial


def norm(parameters):
    values=[p.grad.float().norm() for p in parameters if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(values))) if values else 0.


def check(root, clip, producer, consumer):
    rt,opts=load_producer(producer,root/'load')
    comp=frozen_consumer(rt,opts,consumer)
    pipe=rt.pipeline
    dev=rt.runtime_device
    torch.manual_seed(173)
    module=SpatialInjector().to(dev)
    with np.load(clip,allow_pickle=False) as record:
        views={k:record[k] for k in VIEWS}
        q=record['q']
        def condition(key,index):
            return torch.from_numpy(record[key][index]).to(dev)[None]
        track=Motion(condition('masks',slice(None)),condition('arm_uv',slice(1,None)),
                     condition('obj_uv',slice(1,None)),condition('interacting',slice(None)))
    obs=observation(q,views)
    q_gpu=torch.from_numpy(q).to(dev)
    with torch.no_grad():
        batch=pipe.canonicalize({name:torch.from_numpy(views[k])
                                  for name,k in zip(rt.config.data.camera_names,VIEWS,strict=True)})
        assets=pipe.visual_tower.frontend.reference_assets
        z=assets.encode_video(batch.video.to(dev),placements=batch.placements,reset_cache=True).detach().clone()
        text=assets.encode_text(('',),device=dev,dtype=torch.bfloat16).detach()
        pipe.visual_tower.reset_runtime_state()
    assert z.shape==(1,48,5,8,16)
    i0=z[:,:,0,:,:8]
    select=dual_stream_execution.select_attention_profile_mask

    def dense(profile,**kw):
        kw['prefer_flex']=False
        return select(profile,**kw)

    torch.use_deterministic_algorithms(True)
    try:
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH),patch.object(native,'SEED',173), \
                patch.object(dual_stream_execution,'select_attention_profile_mask',dense):
            ref=native.block(rt,comp,0,'empty',obs)
            lora=adapters(pipe)
            with inject_spatial(rt,module,i0,track) as stats:
                test=native.block(rt,comp,0,'empty',obs)
        zero=dict(max_abs_latent=float((ref['pred']-test['pred']).abs().max()),
                  max_abs_action=float(np.abs(ref['actions']-test['actions']).max()),
                  deterministic=True,sdpa='math',latent_shape=list(ref['pred'].shape),stats=stats,
                  original_seconds=ref['total'],injected_seconds=test['total'],peak_memory=test['memory'])
        write_json('spatial_zero_equivalence.json',zero,root)
        print('zero',zero,flush=True)
        assert zero['max_abs_latent']==zero['max_abs_action']==0. and stats['calls']==20
        assert stats['layer_calls']==20*len(module.layers)
    finally:
        torch.use_deterministic_algorithms(False)
    del ref,test

    pipe.zero_grad(set_to_none=True)

    def intervention(rt,module,motion,_arm):
        return inject_spatial(rt,module,i0,motion)

    rows=[]
    for step in (0,1):
        module.zero_grad(set_to_none=True)
        lora.zero_grad(set_to_none=True)
        start=torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        with patch.object(sibling,'intervention',intervention):
            value,_=sibling.loss_for(rt,module,'spatial',(z,q_gpu,track),text,173)
            value.backward()
        output=[norm(head.parameters()) for head in module.output]
        backbone=[norm(adapter.parameters()) for adapter in lora]
        lora_up=[norm([adapter.up]) for adapter in lora]
        lora_down=[norm([adapter.down]) for adapter in lora]
        row=dict(step=step,fm=float(value.detach()),injector_head_grad_norms=output,
                 lora_qv_grad_norms=backbone,lora_qv_up_grad_norms=lora_up,lora_qv_down_grad_norms=lora_down,
                 appearance_grad=norm(module.appearance.parameters()),
                 space_time_encoder_grad=norm(module.encoder.parameters()),
                 peak_allocated_GiB=torch.cuda.max_memory_allocated(dev)/2**30,
                 additional_GiB=(torch.cuda.max_memory_allocated(dev)-start)/2**30)
        print('gradient',row,flush=True)
        vals=[*output,*backbone,row['appearance_grad'],row['space_time_encoder_grad'],row['fm']]
        assert np.isfinite(vals).all() and min(output)>0. and min(backbone)>0.
        assert np.isfinite(lora_up+lora_down).all() and min(lora_up)>0.
        assert all((g==0. if step==0 else g>0.) for g in lora_down)
        assert all((g==0. if step==0 else g>0.) for g in vals[-3:-1])
        rows.append(row)
        if step==0:
            with torch.no_grad():
                for p in [*module.output.parameters(),*lora.parameters()]:
                    p.add_(p.grad,alpha=-1e-2)
    with torch.no_grad(),inject_spatial(rt,module,i0,track) as active:
        native.block(rt,comp,0,'empty',obs)
    assert active['wrist_max']==active['untouched_max']==0. and active['external_residual_max']>0.
    write_json('spatial_gradient_audit.json',dict(clip=str(clip),gradient=rows,active_residuals=active,
        injected_blocks=[i+1 for i in module.layers],injector_params=sum(p.numel() for p in module.parameters()),
        lora_params=sum(p.numel() for p in lora.parameters()),consumer='frozen A'),root)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('clip',type=Path)
    p.add_argument('--producer',default='cuda:0')
    p.add_argument('--consumer',default='cuda:1')
    a=p.parse_args()
    check(a.root,a.clip,a.producer,a.consumer)
