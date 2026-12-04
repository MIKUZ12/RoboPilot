"""Use an audited robot-video-only initialization inside the matched VTA execution layout."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils import parametrize
import yaml

from open_wam.evals import libero_policy_runtime as libero
from open_wam.runtime.checkpoints import CheckpointLoadReport,notify_checkpoint_loaded
import vta_cf_ablation as experiment
from vta_cf_ablation_data import save,SINGLE
from idm_book_data import ROOT,VIEWS
import vta_sibling_probe as sibling
import run_vta_val_baseline as native
from eval_vta_tracks import observation

BASE=ROOT/'ckpt/OpenWAM-Pretraining'
OLD=ROOT/'ckpt/OpenWAM-VTA-LIBERO10'
CONTROL=ROOT/'experiments/vta-cf-objectives-bZMAsG4B'
MODEL=BASE/'model_state.pt'
ALLOWED_NONVIDEO=('visual_tower.core.action_', 'visual_tower.core.runtime_stream_adapters.',
                  'policy_variant.action_expert.','visual_tower.core.proprio_hidden_context_encoder.')

def nonvideo(key):
    return key.startswith(ALLOWED_NONVIDEO) or bool(re.fullmatch(r'policy_variant\.packed_block_stack\.packed_blocks\.\d+\.action_block\..+',key))

def transfer(pipe,path,folder):
    assert Path(path).resolve()==MODEL
    source=torch.load(path,weights_only=True,mmap=True,map_location='cpu')['model_state_dict']
    target=pipe.state_dict();mapped={};skipped={};mapping={}
    for k,v in source.items():
        dest=re.sub(r'^visual_tower\.core\.blocks\.(\d+)\.',r'policy_variant.packed_block_stack.packed_blocks.\1.video_block.',k)
        assert dest not in mapped
        if dest not in target or target[dest].shape!=v.shape:
            assert nonvideo(k) and nonvideo(dest),(k,tuple(v.shape),None if dest not in target else tuple(target[dest].shape))
            skipped[k]={'checkpoint':list(v.shape),'wrapper':None if dest not in target else list(target[dest].shape)}
            continue
        mapped[dest]=v;mapping[k]=dest
    missing=set(target)-mapped.keys()
    assert all(nonvideo(k) for k in missing),sorted(missing-set(k for k in missing if nonvideo(k)))
    video_keys=[k for k in target if not nonvideo(k)]
    assert all(k in mapped for k in video_keys)
    assert sum('.video_block.' in k for k in mapped)==810
    # Explicit neutral values for the absent action-only slots and additive proprio path.
    # The external action expert is a separate, strictly loaded mixed-IDM runtime.
    for k in missing: mapped[k]=torch.zeros_like(target[k])
    report=pipe.load_state_dict(mapped,strict=True)
    assert not report.missing_keys and not report.unexpected_keys
    notify_checkpoint_loaded(pipe,loaded_state_keys=frozenset(mapped),missing_state_keys=frozenset())
    # Verify every video tensor as it will be consumed (account for runtime dtype).
    actual=pipe.state_dict()
    assert all(torch.equal(actual[k],mapped[k].to(actual[k])) for k in video_keys)
    src_params=sum(source[k].numel() for k in source if not nonvideo(k))
    runtime_params=sum(target[k].numel() for k in video_keys)
    assert src_params==runtime_params
    if not (folder/'load.json').exists():
        save(folder/'load.json',dict(source=str(path),source_tensors=len(source),mapped_source_tensors=len(mapping),
            video_keys_loaded=len(video_keys),video_parameters_loaded=runtime_params,video_parameter_coverage=1.,
            source_shape_exclusions=skipped,explicit_neutral_target_keys=sorted(missing),source_to_runtime=mapping,
            all_video_tensors_equal_after_dtype_conversion=True,consumer_checkpoint=str(native.IDM),
            runtime_config_only=str(OLD/'resolved_config.yaml'),disk_model_bytes=MODEL.stat().st_size))
    return CheckpointLoadReport(Path(path),(),())

class RobotExperiment(experiment.Experiment):
    def audit(self,samples):
        super().audit(samples)
        if self.phase!='single' or (self.out/'interface.json').exists():return
        clips,_,_=self.inputs(SINGLE)
        obs=observation(clips[0][0][0],clips[0][2])
        with torch.no_grad(),parametrize.cached():
            native_out=native.block(self.rt,self.comp,3343,'empty',obs)
            with sibling.intervention(self.rt,self.mod,samples[0][2],'B') as hits:
                controlled=native.block(self.rt,self.comp,3343,'empty',obs)
            assert hits['calls']==20
            diff=float((native_out['pred']-controlled['pred']).abs().max())
            assert diff==0 and np.array_equal(native_out['actions'],controlled['actions'])
        # Check the consumer's independent reference frontend on the original paired RGB.
        with torch.no_grad():
            cp=self.comp.runtime.pipeline
            view_pack=cp.canonicalize({n:torch.from_numpy(clips[0][2][k]) for n,k in zip(self.comp.runtime.config.data.camera_names,VIEWS,strict=True)})
            az=cp.visual_tower.frontend.reference_assets.encode_video(view_pack.video.to(self.comp.runtime.runtime_device),
                placements=view_pack.placements,reset_cache=True)
            latent_delta=float((az.to(samples[0][0])-samples[0][0]).abs().max())
            assert latent_delta==0
        with torch.no_grad():
            z,q,uv=samples[0]; z2=samples[1][0]
            f=self.forward((z,q,uv),self.pure_seed)
            alt=self.forward((z2,q,uv),self.pure_seed)
            neutral=self.forward((z,q+1,uv),self.pure_seed)
            no_future_leak=float((f[1]-alt[1]).abs().max())
            no_untrained_state=float((f[1]-neutral[1]).abs().max())
            assert no_future_leak==0 and no_untrained_state==0,(no_future_leak,no_untrained_state)
        self.opt.zero_grad(set_to_none=True)
        val=self.objectives(samples,self.inputs(SINGLE)[2],17001)[0]
        norm=lambda ps:float(torch.stack([p.grad.float().square().sum() for p in ps]).sum().sqrt())
        enc,low=norm(self.encoder),norm(self.adapter)
        assert np.isfinite([val['fm'],enc,low]).all() and enc>0 and low>0
        self.opt.zero_grad(set_to_none=True)
        row=dict(zero_init_future_latent_max_diff=diff,freeze_A_action_max_diff=0.,producer_consumer_gt_encode_max_diff=latent_delta,
            generated_shape=list(controlled['pred'].shape),consumer_action_shape=list(controlled['actions'].shape),
            initial_encoder_grad=enc,initial_lora_grad=low,initial_loss=val,
            pure_noise_clean_future_swap_max_diff=no_future_leak,unused_proprio_swap_max_diff=no_untrained_state,
            cfg=1,denoising_steps=20,consumer_text=None,proprio_adapter='zero additive term; absent in robot-video pretraining')
        save(self.out/'interface.json',row)

def run(folder,phase,arm):
    out=folder/phase/arm;out.mkdir(parents=True,exist_ok=True)
    old=libero.load_pipeline_checkpoint
    runtime=experiment.runtime;original_options=native.producer_options
    def get_options():
        return replace(original_options(),config=OLD/'resolved_config.yaml',checkpoint=MODEL,source='robot-video-pretrained matched video route')
    def load(pipe,path,**kw):
        if Path(path).resolve()==MODEL:return transfer(pipe,path,out)
        assert Path(path).resolve()==native.IDM/'model_state.pt',path
        return old(pipe,path,**kw)
    configs=[yaml.safe_load((p/'resolved_config.yaml').read_text()) for p in (BASE,OLD)]
    keys=('latent_channels','latent_stride','patch_size_t','patch_size_h','patch_size_w','hidden_size','num_layers','num_heads',
        'attention_head_dim','ffn_dim','text_dim','freq_dim','cross_attn_norm','rope_max_seq_len','latent_norm_eps')
    assert all(configs[0]['backbone'][k]==configs[1]['backbone'][k] for k in keys)
    assert all(c['training']['video_sigma_shift']==5 and c['training']['video_num_train_timesteps']==1000 for c in configs)
    assert configs[1]['backbone']['load_reference_core_weights'] is False
    with ExitStack() as stack:
        stack.enter_context(patch.object(native,'VTA',BASE))
        stack.enter_context(patch.object(native,'producer_options',get_options))
        stack.enter_context(patch.object(libero,'load_pipeline_checkpoint',load))
        # Only runtime configuration comes from the downstream recipe.
        # Its VTA archive must never be opened, even if a future helper changes.
        read=torch.load
        def guarded(path,*a,**kw):
            if isinstance(path,(str,Path)):assert Path(path).resolve()!=OLD/'model_state.pt','downstream video weights forbidden'
            return read(path,*a,**kw)
        stack.enter_context(patch.object(torch,'load',guarded))
        job=RobotExperiment(folder,phase,arm)
        job.run()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('phase',choices=['single','multi'])
    p.add_argument('arm',choices=['B0','B1','B2']);args=p.parse_args();run(args.folder,args.phase,args.arm)
