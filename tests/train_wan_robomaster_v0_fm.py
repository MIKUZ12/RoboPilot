"""Full-budget V0 with one objective: native future-video flow matching."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import timedelta
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils import parametrize

from eval_vta_tracks import observation
from idm_book_data import ROOT, VIEWS, write_json
from open_wam.configs.enums import BatchingMode, ReferenceAssetsDevicePolicy
from open_wam.models.common.flow_supervision import masked_video_flow_match_loss
from open_wam.models.policy_variants import PolicyTrainBatch
from open_wam.models.policy_variants.dual_expert import dual_stream_execution, packed_training
from run_b1_mixed import frozen_consumer, load_producer
import run_vta_val_baseline as native
from train_vta_tracks import adapters
from wan_robomaster_spatial import Motion, SpatialInjector, inject_spatial
from wan_robomaster_v0_data import Sampler, mirror, read, sha, window


STEPS=2000
SAVES=(500,1000,1500,2000)
LR=(1e-4,3e-5)
BATCH=8
WARMUP=100
SEED=173


def norm(parameters):
    values=[p.grad.detach().float().norm() for p in parameters if p.grad is not None]
    return torch.stack(values).norm() if values else torch.tensor(0.)


class Model:
    def __init__(self,out,device,consumer=None,*,gpu_training_vae=False):
        self.device=torch.device(device)
        self.gpu_training_vae=gpu_training_vae
        self.rt,opts=load_producer(str(device),out/'loader'/str(device).replace(':','_'))
        self.pipe=self.rt.pipeline
        torch.manual_seed(733)
        self.lora=adapters(self.pipe)
        torch.manual_seed(731)
        self.mod=SpatialInjector().to(self.device)
        self.assets=self.pipe.visual_tower.frontend.reference_assets
        self.assets.vae.eval().requires_grad_(False)
        self.text=self.assets.encode_text(('',),device=self.device,dtype=torch.bfloat16).detach()
        # Keep the cached empty prompt and move only the frozen VAE to this rank's GPU.
        if gpu_training_vae:
            self.assets.config=replace(self.assets.config,reference_assets_device_policy=ReferenceAssetsDevicePolicy.RUNTIME)
            self.assets.vae.to(device=self.device,dtype=torch.bfloat16)
        self.injector=list(self.mod.parameters());self.adapter=list(self.lora.parameters())
        self.params=self.injector+self.adapter
        assert (sum(p.numel() for p in self.injector),sum(p.numel() for p in self.adapter))==(3167000,5898240)
        assert {id(p) for p in self.pipe.parameters() if p.requires_grad}=={id(p) for p in self.adapter}
        self.opt=torch.optim.AdamW([dict(params=self.injector,lr=LR[0]),dict(params=self.adapter,lr=LR[1])],weight_decay=.01)
        assert {id(p) for group in self.opt.param_groups for p in group['params']}=={id(p) for p in self.params}
        self.comp=frozen_consumer(self.rt,opts,consumer) if consumer else None
        if self.comp is not None:
            assert not any(p.requires_grad for p in self.comp.runtime.pipeline.parameters())

    @torch.no_grad()
    def encode(self,clips,pipeline=None):
        pipe=pipeline or self.pipe
        asset=pipe.visual_tower.frontend.reference_assets
        dev=next(pipe.visual_tower.core.parameters()).device
        p=pipe.canonicalize({n:torch.from_numpy(np.stack([x['views'][k] for x in clips]))
                            for n,k in zip(self.rt.config.data.camera_names,VIEWS,strict=True)})
        z=asset.encode_video(p.video.to(dev),placements=p.placements,reset_cache=True).detach().clone()
        if self.gpu_training_vae and pipe is self.pipe:
            param=next(asset.vae.parameters())
            assert param.device==self.device and param.dtype==torch.bfloat16 and not param.requires_grad
        assert z.shape==(len(clips),48,5,8,16),z.shape
        return z

    def load_batch(self,entries):
        clips=[window(e['row'],e['anchor']) for e in entries]
        z=self.encode(clips)
        def tensor(key,dtype,start=None):
            values=np.stack([v[key] if start is None else v[key][start:] for v in clips])
            return torch.as_tensor(values,device=self.device,dtype=dtype)
        motion=Motion(tensor('masks',torch.bool),tensor('arm',torch.float32,1),
                      tensor('obj',torch.float32,1),tensor('interacting',torch.bool,1))
        return clips,(z,tensor('q',torch.float32),motion,[e['noise_seed'] for e in entries])

    def flow(self,data,*,record=False,audit=False):
        z,q,motion,seeds=data
        tower=self.pipe.visual_tower
        variant=self.pipe.policy_variant
        visual=[];prepared=[]
        for i in range(len(z)):
            latent=z[i:i+1,:,1:]
            inputs=PolicyTrainBatch(actions=z.new_zeros(1,16,7,dtype=torch.float32),
                action_mask=z.new_ones(1,16,7,dtype=torch.float32),state=q[i:i+1,None],extra=dict(
                condition_latents=z[i:i+1,:,:1],task_text=('',),proprio_context_frames=q[i:i+1,None].expand(1,4,-1),
                metadata=dict(sampled_chunk_size=4,sampled_window_size=30,history_frames=1,chunk_origin_frame=0)))
            view=self.pipe.prepare_visual_outputs_from_latents(latent,task_text=('',),text_context=self.text)
            visual.append(view)
            prepared.append(variant.prepare_train_inputs(view,inputs))

        original=packed_training.build_video_flow_match_train_artifacts
        noise_position=0

        def independent_noise(video_latents,**kwargs):
            nonlocal noise_position
            assert video_latents.shape[0]==1
            seed=seeds[noise_position];noise_position+=1
            n=self.rt.config.training.video_num_train_timesteps
            idx=int(np.random.default_rng(seed).integers(n))
            kwargs['timestep_ids']=torch.full((1,video_latents.shape[2]),idx,device=self.device,dtype=torch.long)
            generator=torch.Generator(device=self.device).manual_seed(seed)
            def normal(x,**_kwargs):
                return torch.randn(x.shape,dtype=x.dtype,device=x.device,generator=generator)
            with patch.object(torch,'randn_like',normal):
                return original(video_latents,**kwargs)

        with torch.autocast('cuda',dtype=torch.bfloat16), \
             patch.object(packed_training,'build_video_flow_match_train_artifacts',independent_noise), \
             inject_spatial(self.rt,self.mod,z[:,:,0,:,:8],motion,audit=audit,record_norms=record) as stats:
            if len(z)==1:
                policies=[variant.forward_train(tower,visual[0],prepared[0])]
            else:
                policies=variant.forward_train_batch(tower,visual,prepared,batching_mode=BatchingMode.PACKED)
        assert noise_position==stats['calls']==len(z) and stats['layer_calls']==15
        results=[]
        for policy in policies:
            art=policy.decoder_artifacts.payload.video
            if audit:
                assert art.flow_pred.shape==(1,48,5,8,16)
                assert art.future_loss_mask.flatten().tolist()==[0,1,1,1,1]
            results.append(masked_video_flow_match_loss(flow_pred=art.flow_pred,targets=art.targets,
                timesteps=art.timesteps,scheduler=art.scheduler,future_loss_mask=art.future_loss_mask))
        return torch.stack(results),stats

    def save(self,out,step,resumable=False):
        file=out/('resume.pt' if resumable else f'checkpoint_{step:04d}.pt')
        tmp=file.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(dict(step=step,injector=self.mod.state_dict(),video_qv=self.lora.state_dict(),optimizer=self.opt.state_dict(),
                        objective='video_fm_only'),tmp)
        if resumable:
            tmp.replace(file)
        else:
            os.link(tmp,file);tmp.unlink()

    def restore(self,file,optimizer=False):
        state=torch.load(file,map_location='cpu',weights_only=True)
        assert state['objective']=='video_fm_only'
        self.mod.load_state_dict(state['injector'],strict=True)
        self.lora.load_state_dict(state['video_qv'],strict=True)
        if optimizer:
            self.opt.load_state_dict(state['optimizer'])
        return int(state['step'])


def preflight(out,workers):
    sampler=Sampler(out/'train_index.json',workers)
    fit=Model(out/'preflight','cuda:0','cuda:1')
    clips,batch=fit.load_batch(sampler.draw(1,0)[:1])
    z,q,m,seeds=batch
    consumer=fit.comp.runtime.pipeline
    az=fit.encode(clips,consumer)
    latent_max=float((az.to(z)-z).abs().max())
    assert latent_max==0.
    prefixes=[]
    for n in (0,4,8,12):
        clip=dict(views={k:clips[0]['views'][k][:1+n] for k in VIEWS})
        p=fit.pipe.canonicalize({name:torch.from_numpy(clip['views'][v])
                                for name,v in zip(fit.rt.config.data.camera_names,VIEWS,strict=True)})
        with torch.no_grad():
            before=fit.assets.encode_video(p.video.to(fit.device),placements=p.placements,reset_cache=True).detach().clone()
        err=float((before-z[:,:,:1+n//4]).abs().max())
        assert before.shape[2]==1+n//4 and err==0.
        prefixes.append([n,err])
    select=dual_stream_execution.select_attention_profile_mask
    def dense(mask,**kwargs):
        return select(mask,**{**kwargs,'prefer_flex':False})
    obs=observation(clips[0]['q'],clips[0]['views'])
    torch.use_deterministic_algorithms(True)
    try:
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH),patch.object(dual_stream_execution,'select_attention_profile_mask',dense), \
                parametrize.cached():
            a=native.block(fit.rt,fit.comp,0,'empty',obs)
            with inject_spatial(fit.rt,fit.mod,z[:,:,0,:,:8],m) as slots:
                b=native.block(fit.rt,fit.comp,0,'empty',obs)
    finally:
        torch.use_deterministic_algorithms(False)
    zero=float((a['pred']-b['pred']).abs().max())
    a_zero=float(np.abs(a['actions']-b['actions']).max())
    assert zero==a_zero==slots['wrist_max']==slots['untouched_max']==0. and slots['calls']==20
    assert a['actions'].shape==(16,7) and a['pred'].shape==(1,48,4,8,16)
    # Check single sequence vs packed output before any updates and input/noise
    # independence with two unrelated, synchronized Train windows.
    _,pair=fit.load_batch(sampler.draw(2,0)[:2])
    with torch.no_grad():
        individual=[]
        pz,pq,pm,ps=pair
        for i in range(2):
            cut=lambda x:x[i:i+1]
            mm=Motion(*(cut(getattr(pm,k)) for k in ('masks','arm_uv','obj_uv','interacting')))
            individual.append(fit.flow((cut(pz),cut(pq),mm,ps[i:i+1]),audit=True)[0])
        packed,_=fit.flow(pair,audit=True)
        single=torch.cat(individual)
        torch.testing.assert_close(packed,single,rtol=.015,atol=.001)
    comparison=float((packed-single).abs().max())
    fit.opt.zero_grad(set_to_none=True)
    micro=0
    oom=[]
    for count in (BATCH,4,2,1):
        try:
            _,full=fit.load_batch(sampler.draw(3,0)[:count])
            fit.flow(full,audit=True)[0].mean().backward()
            micro=count
            break
        except torch.cuda.OutOfMemoryError:
            oom.append(count)
            fit.opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    assert micro,'No safe microbatch on the producer device'
    first=dict(head=[float(norm(h.parameters())) for h in fit.mod.output],appearance=float(norm(fit.mod.appearance.parameters())),
               qv_up=[float(norm([h.up])) for h in fit.lora],qv_down=[float(norm([h.down])) for h in fit.lora])
    assert min(first['head'])>0. and min(first['qv_up'])>0. and max(first['qv_down'])==first['appearance']==0.
    # One disposable optimizer update verifies the zero-init gradient chain.
    torch.nn.utils.clip_grad_norm_(fit.params,1.,error_if_nonfinite=True)
    fit.opt.step();fit.opt.zero_grad(set_to_none=True)
    loss,check=fit.flow(full,record=True,audit=True)
    loss.mean().backward()
    second=dict(appearance=float(norm(fit.mod.appearance.parameters())),spacetime=float(norm(fit.mod.encoder.parameters())),
                qv_up=[float(norm([h.up])) for h in fit.lora],qv_down=[float(norm([h.down])) for h in fit.lora])
    assert min(second['appearance'],second['spacetime'],*second['qv_up'],*second['qv_down'])>0.
    assert check['wrist_max']==check['untouched_max']==0. and check['external_residual_max']>0.
    torch.nn.utils.clip_grad_norm_(fit.params,1.,error_if_nonfinite=True)
    cfg=fit.comp.runtime.config
    write_json('engineering_preflight.json',dict(passed=True,zero_init_latent_diff=zero,zero_init_frozen_A_action_diff=a_zero,
        producer_consumer_encoding_diff=latent_max,causal_prefixes=prefixes,action_shape=list(a['actions'].shape),
        future_latent_shape=list(a['pred'].shape),packed_vs_serial_fm_max_abs=comparison,math_sdpa=True,
        first_backward=first,post_update=second,direct_wrist_max=check['wrist_max'],untouched_max=check['untouched_max'],
        trainable=sum(p.numel() for p in fit.params),microbatch=micro,oom_batch_sizes=oom,consumer_action_steps=cfg.inference.action_num_inference_steps,
        gpu_peak_GiB=torch.cuda.max_memory_allocated(0)/2**30,diagnostic_update_discarded=True),out)
    print('ENGINEERING_CHECKS_COMPLETE',micro,flush=True)


def config(out,world,micro):
    scripts=('train_wan_robomaster_v0_fm.py','wan_robomaster_v0_data.py','wan_robomaster_spatial.py',
             'run_vta_tracks.sh','run_b1_mixed.py','run_vta_val_baseline.py','train_vta_tracks.py')
    code={n:sha(Path(__file__).parent/n) for n in scripts}
    repos={}
    for name in ('OpenWAM','LIBERO'):
        path=ROOT/'code'/name
        patch_bytes=subprocess.check_output(['git','-C',str(path),'diff','HEAD','--'])
        repos[name]=dict(head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),
                         dirty_diff_sha256=hashlib.sha256(patch_bytes).hexdigest())
    sources={name:str(ROOT/'ckpt'/name/'model_state.pt') for name in ('OpenWAM-Pretraining','OpenWAM-IDM-Mixed-CF64k')}
    write_json('protocol.json',dict(objective='native masked future Video FM only',checkpoint_steps=SAVES,max_steps=STEPS,
        initialization=sources['OpenWAM-Pretraining'],frozen_A=sources['OpenWAM-IDM-Mixed-CF64k'],
        code_sha256=code,git=repos,torch=torch.__version__,cuda=torch.version.cuda,cf_expert_per_device=[6,2],
        warmup=WARMUP,lr=LR,cosine_floor=.1,dropout=0.,optimizer='AdamW',clip=1.,weight_decay=.01,
        gpus=world,microbatch=micro,accumulation=BATCH//micro,effective_global_batch=world*BATCH,
        gpu_models=[torch.cuda.get_device_name(i) for i in range(world)],seed=dict(injector=731,lora=733,sampling=7331,val=173),
        video_noise='independent Gaussian and independent uniform per-clip scheduler timestep',
        sampling='2 full, 1 dynamic full, 1 dynamic middle, 2 dynamic late CF; 1 full and 1 dynamic expert; uniform anchors within stratum',
        condition_dropout=0.,consumer_text=None,producer_text=[''],cfg=1.,formal_val_checkpoint=2000),out)


def topology_change(out):
    records=[out/n for n in ('local_4h20_handoff.json','mlp_handoff.json') if (out/n).is_file()]
    assert len(records)<=1,'More than one continuation is configured'
    return read(records[0]) if records else None


def train(out):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world in (2,4)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=18))
    try:
        pf=read(out/'engineering_preflight.json');assert pf['passed']
        micro=pf['microbatch'];assert BATCH%micro==0
        change=topology_change(out) if world==4 else None
        if world==4:assert change and change['new_world']==4
        fit=Model(out if world==2 else out/change.get('target','mlp_4gpu'),f'cuda:{rank}',gpu_training_vae=True)
        sampler=Sampler(out/'train_index.json',world)
        operational=out/'resume.pt'
        public=sorted(out.glob('checkpoint_*.pt'))
        saved=[(int(p.stem.split('_')[-1]),p) for p in public]
        if operational.is_file():
            state=torch.load(operational,map_location='cpu',weights_only=True)
            saved.append((int(state['step']),operational));del state
        start,selected=max(saved) if saved else (0,None)
        if world==4:
            assert start>=change['resume_step']>0 and change['new_global_batch']==32
            if start==change['resume_step']:
                selected=mirror(change['checkpoint'])
                if rank==0:assert sha(selected)==change['checkpoint_sha256']
                dist.barrier()
        if selected is not None:
            assert fit.restore(selected,optimizer=True)==start
        if world==4:
            if rank==0:
                write_json(f'topology_4gpu_cuda_vae_from_{start:04d}_{time.time_ns()}.json',dict(previous_updates=start,workers=world,
                    microbatch=micro,per_device_batch=BATCH,global_batch=world*BATCH,
                    checkpoint_restore_verified=True,source_code_sha256=sha(Path(__file__)),
                    training_vae_device=str(next(fit.assets.vae.parameters()).device),
                    training_vae_dtype=str(next(fit.assets.vae.parameters()).dtype),
                    gpu_models=[torch.cuda.get_device_name(i) for i in range(world)]),out)
        if rank==0 and not (out/'protocol.json').exists():
            config(out,world,micro)
        dist.barrier()
        log=out/f'rank{rank}_{start:04d}_{time.time_ns()}.jsonl'
        start_time=time.monotonic()
        with log.open('x',buffering=1) as f:
            import json
            ema=None
            if start:
                logs=sorted(out.glob(f'rank{rank}_*.jsonl'))
                records=[j for p in logs if p!=log for j in map(json.loads,p.open()) if j['step']==start]
                if records:ema=records[-1]['fm_ema']
            for step in range(start+1,STEPS+1):
                tick=time.monotonic()
                torch.cuda.reset_peak_memory_stats(rank)
                fit.opt.zero_grad(set_to_none=True)
                entries=sampler.draw(step,rank)
                values=[];residual=[]
                monitor=step in (1,2) or step%50==0
                for i in range(0,BATCH,micro):
                    _,batch=fit.load_batch(entries[i:i+micro])
                    # The stock training program has distributed geometry
                    # synchronization for routed objectives. Here all geometry
                    # is fixed and Gaussian draws are intentionally rank-local.
                    with patch.object(dist,'is_initialized',return_value=False):
                        loss,stats=fit.flow(batch,record=monitor,audit=step in (1,2))
                        (loss.sum()/BATCH).backward()
                    values.extend(loss.detach().float().cpu().tolist())
                    if monitor:
                        assert stats['wrist_max']==stats['untouched_max']==0.
                        residual.append(torch.stack(stats['norms']).mean(1))
                if any(p.grad is None for p in fit.params):raise RuntimeError('A trainable tensor has no gradient')
                shapes=[p.numel() for p in fit.params]
                flat=torch.cat([p.grad.reshape(-1) for p in fit.params]);dist.all_reduce(flat)
                flat.div_(world)
                for p,g in zip(fit.params,flat.split(shapes),strict=True):p.grad=g.view_as(p)
                mod_norm=float(norm(fit.injector));lora_norm=float(norm(fit.adapter))
                total=float(torch.nn.utils.clip_grad_norm_(fit.params,1.,error_if_nonfinite=True))
                assert mod_norm>0 and lora_norm>0 and np.isfinite(values).all()
                if step==2:
                    assert float(norm(fit.mod.appearance.parameters()))>0 and float(norm(fit.mod.encoder.parameters()))>0
                factor=step/WARMUP if step<=WARMUP else .1+.9*(1+math.cos(math.pi*(step-WARMUP)/(STEPS-WARMUP)))*.5
                for group,lr in zip(fit.opt.param_groups,LR,strict=True):group['lr']=factor*lr
                fit.opt.step()
                if step==1:
                    assert all(torch.count_nonzero(p.up) for p in fit.lora)
                    assert all(torch.count_nonzero(h.weight) for h in fit.mod.output)
                fm=float(np.mean(values));ema=fm if ema is None else .98*ema+.02*fm
                example=[dict(source=e['row']['source'],task=e['row']['task'],episode=e['row']['episode'],t=e['anchor'],
                    mm=e['motion_mm'],third=e['third'],phase=e['phase'],stratum=e['stratum'],seed=e['noise_seed'],fm=v)
                         for e,v in zip(entries,values,strict=True)]
                metrics=dict(step=step,workers=world,fm=fm,fm_ema=ema,injector_grad=mod_norm,lora_grad=lora_norm,total_grad=total,
                    options=[factor*l for l in LR],examples=example,wall_s=time.monotonic()-tick,run_s=time.monotonic()-start_time,
                    training_vae_device=fit.device.type,
                    peak_GiB=torch.cuda.max_memory_allocated(rank)/2**30,
                    layer_l2_and_hidden_ratio=torch.stack(residual).mean(0).cpu().tolist() if residual else None)
                f.write(json.dumps(metrics,allow_nan=False)+'\n')
                if step in SAVES or step%25==0:
                    if rank==0:
                        fit.save(out,step,resumable=step not in SAVES)
                        if step in SAVES:operational.unlink(missing_ok=True)
                    dist.barrier()
    finally:
        dist.destroy_process_group()


def summarize(out):
    import json
    counts=Counter();episodes={'cf':set(),'expert':set()}
    change=topology_change(out)
    handoff=change['resume_step'] if change else STEPS
    workers=4 if change else 2
    logs={}
    for rank in range(workers):
        logs[rank]={j['step']:j for p in sorted(out.glob(f'rank{rank}_*.jsonl')) for j in map(json.loads,p.open())
                    if (j['step']<=handoff)==(j.get('workers',2)==2)}
    group=[]
    for step in range(1,STEPS+1):
        rows=[logs[rank][step] for rank in range(2 if step<=handoff else 4)]
        group.append(rows)
        for row in rows:
            assert Counter(e['source'] for e in row['examples'])=={'cf':6,'expert':2}
            for e in row['examples']:
                movement='dynamic' if e['mm']>=30 else 'static' if e['mm']<10 else 'moderate'
                counts[(e['source'],e['task'],e['third'],e['phase'],movement)]+=1
                episodes[e['source']].add((e['task'],e['episode']))
    mean_fm=[float(np.mean([r['fm'] for r in rows])) for rows in group]
    smooth=[]
    for loss in mean_fm:smooth.append(loss if not smooth else .98*smooth[-1]+.02*loss)
    ckpts={s:str(out/f'checkpoint_{s:04d}.pt') for s in SAVES}
    assert all(Path(p).is_file() for p in ckpts.values())
    curve=np.column_stack((np.arange(1,STEPS+1),mean_fm,smooth))
    np.savetxt(out/'fm_curve.csv',curve,delimiter=',',header='optimizer_step,fm_loss,ema',comments='')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    ax.plot(curve[:,0],curve[:,1],color='#8c9fae',alpha=.38,linewidth=.8,label='Global batch mean')
    ax.plot(curve[:,0],curve[:,2],color='#124b6d',linewidth=1.7,label='EMA (0.98)')
    ax.set(xlabel='Optimizer step',ylabel='Future video flow-matching loss',xlim=(1,STEPS))
    ax.set_xticks((1,*SAVES),labels=('1','500','1,000','1,500','2,000'))
    ax.legend(frameon=False);fig.savefig(out/'fm_curve.png',dpi=170);plt.close(fig)
    encode_segments={}
    for rows in group:
        label=f"{len(rows)}_gpu_{rows[0].get('training_vae_device','cpu')}_vae"
        encode_segments.setdefault(label,[]).append(max(r['wall_s'] for r in rows))
    write_json('train_summary.json',dict(updates=STEPS,checkpoints=ckpts,coverage=[[list(k),v] for k,v in sorted(counts.items())],
        vae_timing={k:dict(updates=len(v),median_step_s=float(np.median(v))) for k,v in encode_segments.items()},
        distinct_seen={k:len(v) for k,v in episodes.items()},max_peak_GiB=max(j['peak_GiB'] for rows in group for j in rows),
        step_median_s=float(np.median([max(r['wall_s'] for r in rows) for rows in group])),
        optimizer_wall_s=float(sum(max(r['wall_s'] for r in rows) for rows in group)),
        topology_segments=[dict(start=1,end=handoff,workers=2,global_batch=16)]+(
            [dict(start=handoff+1,end=STEPS,workers=4,global_batch=32)] if change else []),
        first_last_50_fm=[float(np.mean(mean_fm[:50])),float(np.mean(mean_fm[-50:]))]),out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    p.add_argument('phase',choices=('preflight','train','summary'))
    a=p.parse_args();out=a.out.resolve()
    if a.phase=='preflight':preflight(out,2)
    elif a.phase=='train':train(out)
    else:summarize(out)
