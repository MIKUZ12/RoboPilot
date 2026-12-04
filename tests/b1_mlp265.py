"""Capacity ablation of B1 with the exact pure265 data and optimizer schedule."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

import b1_pure265 as pure
from b1_pure265 import Pure265
from diagnose_b1_place import ROOT, read
from eval_vta_tracks import observation
import run_vta_val_baseline as native
from vta_cf_ablation import Experiment
from vta_cf_ablation_data import save, verify_split
import vta_robot_pretrain_ablation as robot
import vta_sibling_probe as sibling
from vta_tracks_data import Tracks

PURE = ROOT / 'experiments/b1-pure265-FgztMJ2D'
STEPS = (500,1000,1500,2000)
ENCODER_PARAMETERS = 2383872


class LearnedTokenInjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(36,512),nn.SiLU(),nn.LayerNorm(512),
                                    nn.Linear(512,512),nn.SiLU())
        self.output=nn.Linear(512,4096)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,uv):
        return self.output(self.features(sibling.trajectory_features(uv)))[None]


def setup(root):
    manifest=read(PURE/'manifest.json')
    assert len(manifest['train'])==265 and len(manifest['train_probe'])==32 and len(manifest['val'])==6
    assert len({p['context'] for p in manifest['train']})==180 and {p['task'] for p in manifest['train']}==set(range(10))
    assert all(p in manifest['train'] for p in manifest['train_probe'])
    db=Tracks()
    verify_split(db)
    for split in ('train','val'):
        for pair in manifest[split]:
            assert pair['context'] in db.splits[split]['contexts']
            assert all(i in db.splits[split]['samples'] for i in pair['ids'])
            assert all(db.samples[i]['context_id']==pair['context'] and db.samples[i]['task_id']==pair['task'] for i in pair['ids'])
    db.close()
    save(root/'protocol.json',dict(encoder_parameters=ENCODER_PARAMETERS,encoder_lr=1e-4,lora_lr=3e-5,
        warmup=0,gradient_clip=1.,optimizer='AdamW',weight_decay=.01,steps=2000,
        schedule_seed=7331,first_noise_seed=17001,effective_batch=8,cf_pairs_per_update=4,
        cfg_text=1.,cfg_trajectory=1.,expert_samples=0,dropout=0.,sigma_gate=.7,lambda_cf=1.,
        optimizer_loop='pure265 unmodified accumulation',manifest_source=str(PURE/'manifest.json'),
        cf_latent_source=str(pure.MIXED/'cf_latents'),monitor_steps=STEPS,monitor_seed=173,
        evaluation_seeds=(173,271,409),additional_full_eval='1500 if one more follow, or tied and 10pp more median response'))
    save(root/'manifest.json',manifest)


class CapacityB1(Pure265):
    encoder_parameters=ENCODER_PARAMETERS

    def __init__(self,root,phase,arm):
        super().__init__(root,phase,arm)
        self.steps=2000
        self.cksteps={0,*STEPS}
        assert self.opt.param_groups[0]['lr']==1e-4 and self.opt.param_groups[1]['lr']==3e-5
        assert not any('basis' in name for name,_ in self.mod.named_buffers())

    def closed(self):
        def score(step):
            rows=[read(p) for p in (self.out/f'eval_{step:04d}/seed173/val').glob('*/metrics.json')]
            assert len(rows)==6
            return sum(r['follow'] for r in rows),float(np.median([r['response'] for r in rows]))
        scores={i:score(i) for i in STEPS}
        best=max(scores,key=lambda s:(*scores[s],-s))
        count15,median15=scores[1500]
        final_count,final_median=scores[2000]
        clearly_better=count15>final_count or (count15==final_count and median15-final_median>=.10)
        target=self.root/'train_done.json'
        if not target.exists():
            save(target,dict(best=best,final=2000,selected=[1500,2000] if clearly_better else [2000],
                primary_seed_scores=scores,extra_node_qualified=clearly_better,
                extra_rule='1500 gains one follow, or ties with at least ten percentage points more median response'))


def check_zero(job):
    pair=job.train[0]
    clips,samples,_=job.inputs(pair)
    obs=observation(clips[0][0][0],clips[0][2])
    for layer in job.rt.pipeline.policy_variant.packed_block_stack.packed_blocks:
        assert hasattr(layer.video_block,'attn2')
    assert len(job.rt.pipeline.policy_variant.packed_block_stack.packed_blocks)==30
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH),patch.object(native,'SEED',173):
            ref=native.block(job.rt,job.comp,pair['context'],'empty',obs)
            with sibling.intervention(job.rt,job.mod,samples[0][2],'B') as count:
                test=native.block(job.rt,job.comp,pair['context'],'empty',obs)
            assert count['calls']==20
    finally:
        torch.use_deterministic_algorithms(old)
    delta=float((ref['pred']-test['pred']).abs().max())
    act_error=float(np.max(np.abs(ref['actions']-test['actions'])))
    assert ref['pred'].shape==(1,48,4,8,16) and delta==0. and act_error==0.
    return dict(max_abs_latent=delta,max_abs_action=act_error,shape=list(ref['pred'].shape),
        seed=173,sampler_steps=20,backend='Math SDPA',deterministic=True,positive_condition_calls=20)


def gradients(job,batch_start):
    job.opt.zero_grad(set_to_none=True)
    values=[]
    for micro in range(job.accum):
        slot=batch_start+micro
        _,samples,w=job.inputs(job.train[job.order[slot]])
        metrics,_=job.objectives(samples,w,17001+slot,training=True)
        values.append(metrics)
    def norm(parameters):
        grads=[p.grad.float().norm() for p in parameters]
        return float(torch.linalg.vector_norm(torch.stack(grads)))
    hidden_blocks={str(i):norm(layer.parameters(recurse=False)) for i,layer in enumerate(job.mod.features)
                   if any(True for _ in layer.parameters(recurse=False))}
    per_layer=[dict(block=i,q=norm(job.lora[2*i].parameters()),v=norm(job.lora[2*i+1].parameters())) for i in range(30)]
    head=norm(job.mod.output.parameters())
    assert head>0 and all(x[k]>0 for x in per_layer for k in ('q','v'))
    assert np.isfinite([head,*hidden_blocks.values(),*(x[k] for x in per_layer for k in ('q','v'))]).all()
    assert all((x==0. if batch_start==0 else x>0.) for x in hidden_blocks.values())
    total=float(torch.nn.utils.clip_grad_norm_(job.params,1.,error_if_nonfinite=True))
    return dict(output_pre_clip=head,hidden_module_pre_clip=hidden_blocks,lora_30_layers_pre_clip=per_layer,
        all_pre_clip=total,b1_microbatches=values)


def smoke(job):
    assert not list(job.out.glob('checkpoint_*.pt'))
    parity=check_zero(job)
    first=gradients(job,0)
    job.opt.step()
    second=gradients(job,job.accum)
    job.audit(job.inputs(job.train[0])[1])
    save(job.root/'startup.json',dict(zero_init=parity,step0_backward=first,after_disposable_update=second,
        encoder_parameters=job.encoder_parameters,smoke_model_discarded=True,
        note='The strictly zero output matrix blocks all hidden gradients on the first backward. The disposable update is excluded from the formal training and optimizer.'))
    job.db.close()
    print('STARTUP_OK',parity,first['output_pre_clip'],second['hidden_module_pre_clip'],flush=True)


def alternate_seeds(job):
    # Reuse one model load for both additional inference seeds.
    for seed in (271,409):
        pure.post(job,'seed',seed)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=('setup','smoke','train','seeds','closed'))
    parser.add_argument('--demo',type=int,choices=(14,22,43))
    args=parser.parse_args()
    if args.stage=='setup':
        setup(args.root)
        return
    if args.stage=='train':
        assert (args.root/'startup.json').exists()
    actions=dict(smoke=smoke,train=Experiment.run,seeds=alternate_seeds,
                 closed=lambda job:pure.post(job,'closed',args.demo))
    with patch.object(robot,'RobotExperiment',CapacityB1),patch.object(sibling,'TokenInjector',LearnedTokenInjector), \
         patch.object(pure,'CHECKPOINTS',STEPS),patch.object(CapacityB1,'run',actions[args.stage]):
        robot.run(args.root,'multi','B1')


if __name__=='__main__':
    main()
