"""Phase-stratified B1 training and frozen-A validation on the locked Val panel."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.utils import parametrize

from open_wam.evals import libero_policy_runtime as libero
from open_wam.evals.libero_policy_composition import ActionConsumerLoadOptions, load_video_action_composition
from open_wam.models.common.denoising_cache import DenoisingCache
from open_wam.models.policy_variants.dual_expert import inference as dual
from open_wam.configs.enums import PolicyOutputModality

import run_vta_val_baseline as native
import vta_sibling_probe as sibling
import vta_robot_pretrain_ablation as base
from diagnose_b1_place import read
from eval_vta_tracks import montage, observation, pixel_metrics, relative_response
from idm_book_data import VIEWS
from train_vta_tracks import adapters
from visualize_vta_track_pairs import wrist_response
from vta_cf_ablation import Experiment
from vta_cf_ablation_data import save, verify_split
from vta_tracks_data import Tracks, cos

WARM_SEED = 847
DROPOUT = .10
PRIMARY = 173
SEEDS = (173,271,409)
SCALES = (1.,1.5,2.)
STAGES = ('open','lift_transition','carry','near_slot','tail')


@contextmanager
def guidance(rt, module, uv, scale):
    if scale == 1.:
        with parametrize.cached(), sibling.intervention(rt,module,uv,'B') as stats:
            yield
        assert stats['calls']==20
        return
    original = dual.denoise_video_action
    counts = [0,0]
    def denoise(prepared, **kwargs):
        if kwargs['requested'] != frozenset({PolicyOutputModality.VIDEO}) or kwargs['supplied']:
            return original(prepared,**kwargs)
        fn = kwargs['predict']
        empty_cache = DenoisingCache() if kwargs['inference'].use_cache else None
        def predict(state, cache):
            with sibling.intervention(rt,module,uv,'B'):
                pos,action = fn(state,cache)
            with sibling.intervention(rt,module,None,'B'):
                neg,_ = fn(state,empty_cache)
            counts[0]+=1
            counts[1]+=1
            return (neg.float()+scale*(pos.float()-neg.float())).to(pos),action
        return original(prepared,**{**kwargs,'predict':predict})
    with parametrize.cached(),patch.object(dual,'denoise_video_action',denoise):
        yield
    assert counts==[20,20],counts


def joined_options(device):
    return replace(native.producer_options(),config=base.OLD/'resolved_config.yaml',checkpoint=base.MODEL,
        runtime_device=device,action_device=device,frontend_device=device,decode_device=device,
        set_overrides=('inference.guidance_scale=1.0','training.enabled_objectives=[latent]'))


def load_producer(device, log_dir):
    log_dir.mkdir(parents=True,exist_ok=True)
    options=joined_options(device)
    def strict_video_transfer(pipe,path,**kw):
        assert Path(path).resolve()==base.MODEL
        return base.transfer(pipe,path,log_dir)
    with patch.object(libero,'load_pipeline_checkpoint',strict_video_transfer):
        rt=libero.load_libero_policy_runtime(options)
    rt.pipeline.eval().requires_grad_(False)
    assert rt.config.inference.video_num_inference_steps==20 and rt.config.inference.guidance_scale==1.0
    return rt,options


def frozen_consumer(rt, options, device):
    settings=ActionConsumerLoadOptions(config=native.IDM/'resolved_config.yaml',checkpoint=native.IDM/'model_state.pt',
        set_overrides=('backbone.load_text_conditioning=false',), runtime_device=device,action_device=device,frontend_device=device)
    comp=load_video_action_composition(primary_runtime=rt,primary_options=options,consumer_options=settings)
    comp.runtime.pipeline.eval().requires_grad_(False)
    assert not comp.runtime.pipeline.visual_tower.frontend.reference_assets.has_text_encoder
    return comp


class Mixed:
    forward = Experiment.forward
    pure = Experiment.pure
    injector_factory = None
    encoder_parameters = 2768
    cf_slots = 2

    def __init__(self,root,device,load_dir):
        self.root=root
        self.rt,self.options=load_producer(device,load_dir)
        self.dev=self.rt.runtime_device
        self.comp=None
        self.db=Tracks()
        verify_split(self.db)
        self.manifest=read(root/'manifest.json')
        self.assets=self.rt.pipeline.visual_tower.frontend.reference_assets
        with torch.no_grad():
            self.text=self.assets.encode_text(("",),device=self.dev,dtype=torch.bfloat16).detach().clone()
        assert self.text.shape==(1,512,4096)
        torch.manual_seed(733)
        self.lora=adapters(self.rt.pipeline)
        torch.manual_seed(731)
        factory=self.injector_factory or sibling.TokenInjector
        self.mod=factory().to(self.dev)
        self.encoder=list(self.mod.parameters())
        self.adapter=list(self.lora.parameters())
        self.params=self.encoder+self.adapter
        assert sum(p.numel() for p in self.encoder)==self.encoder_parameters and len(self.lora)==60
        assert {id(p) for p in self.rt.pipeline.parameters() if p.requires_grad}=={id(p) for p in self.adapter}
        self.opt=torch.optim.AdamW([dict(params=self.encoder,lr=1e-4),dict(params=self.adapter,lr=3e-5)],weight_decay=.01)
        self.memory={}
        cache=self.root/'expert_latents'
        cache.mkdir(exist_ok=True)

    @torch.no_grad()
    def encode(self,views):
        pipe=self.rt.pipeline
        pack=pipe.canonicalize({n:torch.from_numpy(views[k]) for n,k in zip(self.rt.config.data.camera_names,VIEWS,strict=True)})
        z=self.assets.encode_video(pack.video.to(self.dev),placements=pack.placements,reset_cache=True).detach().clone()
        assert z.shape==(1,48,5,8,16)
        return z

    def cf(self,pair,phase='train',images=False):
        task=pair['task']
        ids=tuple(pair['ids'])
        assert pair['context'] in self.db.splits[phase]['contexts'] and all(e in self.db.splits[phase]['samples'] for e in ids)
        key=(phase,ids)
        if key not in self.memory or images:
            samples=[]
            clips=[self.db.clip('cf',task,ep,0,images=(phase=='val' or images)) for ep in ids]
            for ep,(q,act,view) in zip(ids,clips):
                if phase=='train':
                    z=torch.load(self.root/f'cf_latents/{ep}.pt',map_location=self.dev,weights_only=True)
                else:
                    z=self.encode(view)
                samples.append((z,torch.from_numpy(q[0]).to(self.dev),self.db.uv(task,q[:,:3])))
            assert torch.equal(samples[0][0][:,:,:1],samples[1][0][:,:,:1]) and torch.equal(samples[0][1],samples[1][1])
            self.memory[key]=(samples, clips)
        return self.memory[key]

    def expert(self,entry):
        task,demo,t,_=entry
        assert [task,demo] in self.db.splits['train']['experts']
        path=self.root/'expert_latents'/f'{task}_{demo}_{t}.pt'
        if path.exists():
            try:
                data=torch.load(path,weights_only=True,map_location=self.dev)
                return data['z'],data['q'],data['uv'].cpu().numpy()
            except FileNotFoundError:
                pass
        q,_,views=self.db.clip('expert',task,demo,t)
        z=self.encode(views);uv=self.db.uv(task,q[:,:3])
        data=dict(z=z.cpu(),q=torch.from_numpy(q[0]),uv=torch.from_numpy(uv))
        temporary=path.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(data,temporary)
        os.replace(temporary,path)
        return z,data['q'].to(self.dev),uv

    def checkpoint(self,step):
        out=self.root/f'checkpoint_{step:04d}.pt'
        temporary=out.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(dict(step=step,injector=self.mod.state_dict(),video_qv=self.lora.state_dict(),
                optimizer=self.opt.state_dict(),official=str(base.BASE),training='B1 mixed 50/50, trajectory dropout 0.10'),temporary)
        os.link(temporary,out)
        temporary.unlink()

    def load(self,step,optimizer=False):
        p=torch.load(self.root/f'checkpoint_{step:04d}.pt',weights_only=True,map_location=self.dev)
        assert p['step']==step
        self.mod.load_state_dict(p['injector']);self.lora.load_state_dict(p['video_qv'])
        if optimizer:self.opt.load_state_dict(p['optimizer'])

    def losses(self,samples,seed,drop,source):
        if source=='cf':
            assert len(samples)==2
        else:
            assert len(samples)==1
        outputs=[self.forward((z,q,None if drop else uv),seed) for z,q,uv in samples]
        fm=torch.stack([out[0] for out in outputs]).sum()/8
        applied=False
        cf=fm.new_zeros(())
        if source=='cf':
            a,b=outputs
            assert torch.equal(a[4]['eps'],b[4]['eps']) and torch.equal(a[4]['t'],b[4]['t']) and a[3]==b[3]
            applied=bool(not drop and a[3]>=.7)
            if applied:
                cf=((a[1]-b[1])-(a[2]-b[2])).square().mean()
        # Average FM over samples and differential supervision over all CF slots.
        return fm+cf/self.cf_slots,dict(fm=float(fm.detach())*8/len(samples),cf=float(cf.detach()),
                cf_active=applied,sigma=outputs[0][3],drop=drop)

    def smoke(self):
        p=self.manifest['train'][0]
        samples,clips=self.cf(p,images=True)
        assert torch.equal(self.encode(clips[0][2]),samples[0][0]), 'cached CF VAE encoding differs'
        with torch.no_grad():
            out=self.forward(samples[0],17001)
            sched=out[-1]
            idx=int(sched.sigmas.argmax()); assert float(sched.sigmas[idx])==1.
            n=self.rt.config.training.video_num_train_timesteps
            self.pure_seed=next(s for s in range(100000) if np.random.default_rng(s).integers(n)==idx)
            actual=self.forward((*samples[0][:2],None),17001)
            assert torch.equal(out[1],actual[1])
            # A nonzero encoder output must leave the dropped path exactly unchanged.
            self.mod.output.bias.fill_(.125)
            dropped=self.forward((*samples[0][:2],None),17001)
            changed=self.forward(samples[0],17001)
            self.mod.output.bias.zero_()
            assert torch.equal(dropped[1],actual[1]) and not torch.equal(changed[1],actual[1])
            sigma=out[3]
        assert sigma>=.7
        row=next(e for e in self.manifest['experts'] if e['task']==9 and 'carry' in e['windows'])
        t=row['windows']['carry'][0]
        expert=[self.expert((9,row['demo'],t,'carry'))]
        assert torch.equal(expert[0][0],self.encode(self.db.clip('expert',9,row['demo'],t)[2])), 'cached expert VAE encoding differs'
        rows={}
        for source,drop,src in [('cf',False,samples),('cf',True,samples),('expert',False,expert),('expert',True,expert)]:
            self.opt.zero_grad(set_to_none=True)
            value,info=self.losses(src,17001,drop,source)
            value.backward()
            en=float(torch.stack([v.grad.norm() if v.grad is not None else torch.zeros((),device=self.dev) for v in self.encoder]).norm())
            ln=float(torch.stack([v.grad.norm() for v in self.adapter]).norm())
            assert np.isfinite([en,ln,info['fm']]).all() and ln>0
            assert bool(en>0)==(not drop) and info['cf_active']==(source=='cf' and not drop)
            rows[f'{source}_{drop}']={**info,'encoder_grad':en,'lora_grad':ln}
        self.opt.zero_grad(set_to_none=True)
        return dict(zero_init_equals_dropout=True,dropout_bypasses_nonzero_bias=True,
            shared_noise=True,expert_smoke_demo=row['demo'],expert_smoke_t=row['windows']['carry'][0],encoder_params=2768,lora_params=sum(v.numel() for v in self.adapter),
            measurements=rows,peak_gib=torch.cuda.max_memory_allocated(self.dev)/2**30)


def schedule(manifest,steps):
    rng=np.random.default_rng(WARM_SEED)
    slots=2*steps
    pairs=np.concatenate([rng.permutation(len(manifest['train'])) for _ in range(slots//len(manifest['train'])+1)])[:slots]
    experts=manifest['experts']
    # Give every episode one sample before phase-stratified draws from the full sliding-window reservoir.
    expert_slots=[]
    pool=defaultdict(list)
    for i in rng.permutation(len(experts)):
        e=experts[i]
        stage=rng.choice(sorted(e['windows']))
        expert_slots.append([e['task'],e['demo'],int(rng.choice(e['windows'][stage])),stage])
        for name,windows in e['windows'].items():
            pool[name].extend([e['task'],e['demo'],t,name] for t in windows)
    queues={name:list(rng.permutation(len(pool[name]))) for name in STAGES}
    choices=rng.choice(STAGES,p=(.25,.20,.25,.10,.20),size=4*steps-len(expert_slots))
    for name in choices:
        if not queues[name]:
            queues[name]=list(rng.permutation(len(pool[name])))
        expert_slots.append(pool[name][queues[name].pop()])
    dropped=rng.random((steps,6))<DROPOUT
    return pairs,expert_slots,dropped


@torch.inference_mode()
def one_block(job, ep, scene, uv, scale, seed):
    with patch.object(native,'SEED',seed):
        planner,request=native.first_request(job.rt,job.comp,ep,'empty',scene)
        rec={}
        start=time.monotonic()
        with native.instrument(job.rt,job.comp,rec),guidance(job.rt,job.mod,uv,scale):
            pred=planner.plan(request)
        rec['total']=time.monotonic()-start
    rec['actions']=np.stack([s.raw_action for s in pred.steps])
    return rec


@torch.inference_mode()
def evaluate(job,step,seed,scale):
    folder=job.root/'val'/f'{step:04d}'/f'cfg{scale:g}'/f'seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists():
        return read(folder/'metrics.json')
    results=[]
    for pair in job.manifest['val']:
        samples,clips=job.cf(pair,phase='val')
        obs=observation(clips[0][0][0],clips[0][2])
        uv=np.stack([s[2] for s in samples])
        recs=[one_block(job,pair['task'],obs,u,scale,seed) for u in uv]
        frames=np.stack([native.decoded(job.rt,r) for r in recs])
        gt=np.stack([np.concatenate([v[k] for k in VIEWS],axis=2) for _,_,v in clips])
        gt_actions=np.stack([a for _,a,_ in clips])
        actions=np.stack([r['actions'] for r in recs])
        a=actions[:,:,:3].sum(1);b=gt_actions[:,:,:3].sum(1)
        own=[cos(x,y) for x,y in zip(a,b)];cross=[cos(x,y) for x,y in zip(a,b[::-1])]
        alignment=cos(a[0]-a[1],b[0]-b[1])
        response=relative_response(a[0]-a[1],b[0]-b[1])
        ext=pixel_metrics(frames[:,:,:,:128],gt[:,:,:,:128],uv,False)
        wrist=pixel_metrics(frames[:,:,:,128:],gt[:,:,:,128:],uv,True)
        # The training builder broadcasts a Bernoulli augmentation draw under
        # distributed training. This diagnostic runs on rank 0 with other ranks
        # waiting at the evaluation barrier, so use the original single-process draw.
        with patch.object(torch.distributed,'is_initialized',return_value=False):
            sched=job.forward(samples[0],17001)[-1]
            idx=int(sched.sigmas.argmax());n=job.rt.config.training.video_num_train_timesteps
            job.pure_seed=next(i for i in range(10000) if np.random.default_rng(i).integers(n)==idx)
            pure=job.pure(samples)
        # At the same pure-noise latent, both branches share the same unconditional flow.
        pure['guided_projection']=scale*pure['response']
        pure['guided_flow_diff_norm']=scale*pure['flow_diff']
        montage(folder,pair['context'],gt,frames)
        np.savez_compressed(folder/f"pair_{pair['context']}.npz",generated=frames,gt=gt,uv=uv,actions=actions,gt_actions=gt_actions)
        results.append(dict(context=pair['context'],task=pair['task'],ids=pair['ids'],own=own,cross=cross,
            between=cos(*a),cos=alignment,response=response,follow=bool(alignment>=.5 and response>=.25 and np.all(np.array(own)>cross)),
            external=ext,wrist=wrist,wrist_flow=wrist_response(frames,gt),pure=pure,
            seconds=[r['total'] for r in recs],montage=str(folder/f"pair_{pair['context']}.jpg")))
    metric=dict(step=step,seed=seed,scale=scale,rows=results,following=sum(x['follow'] for x in results),
        median_response=float(np.median([r['response'] for r in results])),
        mean_response=float(np.mean([r['response'] for r in results])),
        median_seconds=float(np.median([s for r in results for s in r['seconds']])))
    save(folder/'metrics.json',metric)
    return metric


def rank_metric(row):
    return row['following'],row['median_response']


def train(root,steps):
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==4
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo',timeout=timedelta(minutes=12))
    try:
        job=Mixed(root,f'cuda:{rank}',root/'loader'/f'rank{rank}')
        device=job.dev
        if rank==0:
            job.comp=frozen_consumer(job.rt,job.options,'cuda:4')
        ckpts=sorted(root.glob('checkpoint_*.pt'))
        start=int(ckpts[-1].stem.split('_')[-1]) if ckpts else 0
        if ckpts:
            job.load(start,optimizer=True)
        pairs,experts,drop=schedule(job.manifest,steps)
        with torch.no_grad():
            flat_init=torch.cat([p.flatten() for p in job.params]).cpu()
            dist.broadcast(flat_init,0)
            flat_init=flat_init.to(device)
            for p,v in zip(job.params,flat_init.split([p.numel() for p in job.params])):
                p.copy_(v.reshape_as(p))
        if rank==0 and not ckpts:
            save(root/'smoke.json',job.smoke())
            job.checkpoint(0)
            save(root/'configuration.json',dict(steps=steps,cf_pairs=len(job.manifest['train']),experts=442,
                optimizer='AdamW',effective_batch=8,lr_encoder=1e-4,lr_video_lora=3e-5,
                weight_decay=.01,gradient_clip=1,devices=os.environ['CUDA_VISIBLE_DEVICES'],dropout=.1,
                fm_denominator=8,cf_denominator=2,period=500,seed_schedule=WARM_SEED))
        if start and rank==0 and start%500==0:
            evaluate(job,start,PRIMARY,1.)
        dist.barrier()
        wall=time.monotonic()
        with (root/f'updates_rank{rank}_{start:04d}_{time.time_ns()}.jsonl').open('x',buffering=1) as log:
            for step in range(start+1,steps+1):
                slot=step-1
                tic=time.monotonic()
                job.opt.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats(device)
                stats=[]
                if rank<2:
                    logical=rank
                    pair=job.manifest['train'][pairs[2*slot+rank]]
                    value,rec=job.losses(job.cf(pair)[0],17001+8*slot+2*rank,bool(drop[slot,logical]),'cf')
                    value.backward()
                    stats.append(dict(source='cf',context=pair['context'],task=pair['task'],**rec))
                else:
                    for k in range(2):
                        i=2*(rank-2)+k
                        entry=experts[4*slot+i]
                        value,rec=job.losses([job.expert(entry)],17001+8*slot+4+i,bool(drop[slot,2+i]),'expert')
                        value.backward()
                        stats.append(dict(source='expert',task=entry[0],demo=entry[1],t=entry[2],phase=entry[3],**rec))
                # Gradients are already scaled by the global denominator.
                flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in job.params])
                # Keep the same global sum even when NCCL stalls on this host.
                flat=flat.cpu()
                dist.all_reduce(flat,op=dist.ReduceOp.SUM)
                flat=flat.to(device)
                for p,segment in zip(job.params,flat.split([p.numel() for p in job.params])):
                    p.grad=segment.view_as(p)
                norm=torch.nn.utils.clip_grad_norm_(job.params,1.,error_if_nonfinite=True)
                job.opt.step()
                torch.cuda.synchronize(device)
                if step == start+1:
                    print(f'rank {rank}: optimizer step {step} committed, gradient norm {float(norm):.6f}',flush=True)
                log.write(json.dumps(dict(step=step,rows=stats,grad=float(norm),elapsed=time.monotonic()-tic,
                    peak_gib=torch.cuda.max_memory_allocated(device)/2**30),allow_nan=False)+'\n')
                if step%500==0 or step==steps or (root/'pause.request').exists():
                    dist.barrier()
                    if rank==0:
                        job.checkpoint(step)
                        if not (root/'pause.request').exists():
                            evaluate(job,step,PRIMARY,1.)
                    dist.barrier()
                    if (root/'pause.request').exists():
                        return
        if rank==0:
            candidates=[read(p) for p in root.glob('val/*/cfg1/seed173/metrics.json')]
            best=max(candidates,key=rank_metric)['step']
            save(root/'train_done.json',dict(final=steps,best=best,seconds=time.monotonic()-wall))
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--steps',type=int,default=3000)
    args=parser.parse_args()
    train(args.root,args.steps)
