"""Train Wan-RoboMaster only on admitted canonical Train windows."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.utils import parametrize

from eval_vta_tracks import montage, observation, pixel_metrics, track
from idm_book_data import VIEWS, write_json
from open_wam.configs.enums import PolicyOutputModality
from open_wam.models.policy_variants.dual_expert import inference as dual
from pilot_wan_robomaster_rebuild import target_window
from run_b1_mixed import frozen_consumer, load_producer
import run_vta_val_baseline as native
from train_vta_tracks import adapters
from visualize_vta_track_pairs import flow, wrist_response
from vta_cf_ablation import Experiment
import vta_sibling_probe as sibling
from vta_tracks_data import cos, Tracks
from vta_cf_ablation_data import verify_split
from wan_robomaster_spatial import Motion, SpatialInjector, inject_spatial


LR=(1e-4,3e-5)
BASE_STEPS=2000
SMOKE_STEPS=80
SEED=173
GATE=dict(min_passed=4,min_pairs=6,action_cos=.5,action_fraction=.05,
          external_cos=.20,external_fraction=.03,wrist_fraction=0.,max_loss_ratio=2.)


def read(path):
    return json.loads(path.read_text())


def pool(root):
    manifest=read(root/'train_manifest.json')
    assert manifest['admitted'] and manifest['version']=='libero10-train-canonical-fork-v1'
    assert manifest['scope']=='full' and manifest['split']=='train'
    cf={b['episode']:b for f in manifest['forks'] for b in f['branches']}
    experts={(r['task'],r['episode']):r for r in manifest['experts'] if r['valid_windows']>0}
    db=Tracks();verify_split(db)
    try:
        assert set(cf)<=set(db.splits['train']['samples'])
        assert set(experts)<={tuple(r) for r in db.splits['train']['experts']}
        for c in cf.values():
            assert c['context']['context_id'] in db.splits['train']['contexts']
            assert Path(c['path']).is_relative_to(root/'cf')
    finally:
        db.close()
    pairs=[p for f in manifest['forks'] for p in f['pairs'] if p['valid_pair']]
    for p in pairs:
        a,b=(cf[x] for x in p['branches'])
        assert a['fork_hash']==b['fork_hash']==p['fork_hash'] and p['same_initial'] and p['start']==0
    return cf,experts,pairs


def window(row,t):
    sl=slice(t,t+17)
    with h5py.File(row['path'],'r') as f:
        assert 0<=t<=len(f['proprio'])-17
        stage=f['phase'][:]
        names=[n.decode() for n in f['names'][:]]
        obj=target_window(stage,t,names,row.get('branch',{}).get('object_name'))
        index=max(obj,0)
        masks=np.unpackbits(f['mask_bits'][t,[0,index+1]],axis=-1,count=128).astype(bool)
        if obj<0:masks[1]=False
        flag=(stage[sl,index]==2) if obj>=0 else np.zeros(17,dtype=bool)
        data=dict(q=f['proprio'][t],actions=f['actions'][t:t+16],arm=f['arm_uv'][sl],
                  obj=f['obj_uv'][sl,index],interacting=flag,masks=masks,
                  eef=f['proprio'][sl,:3],target=None if obj<0 else names[obj])
        if row['source']=='cf':
            data['views']={k:f[k][sl] for k in VIEWS}
        else:
            assert f['frame_ok'][sl].all()
            with h5py.File(row['raw'],'r') as raw:
                obs=raw[f"data/demo_{row['episode']}/obs"]
                data['views']={k:np.ascontiguousarray(obs[k][sl][:,::-1]) for k in VIEWS}
    return data


def shuffled(rng,count,values):
    return [values[i] for _ in range(math.ceil(count/len(values))) for i in rng.permutation(len(values))][:count]


def make_schedule(data,out,budget):
    cf,experts,pairs=pool(data)
    rng=np.random.default_rng(7331)
    probes=[];used=set()
    # Rank by observable physical divergence with separate tasks and forks.
    # Selection uses target motion and masks only, before model outputs exist.
    for p in sorted(pairs,key=lambda p:(p['task']!=6,-p['eef_last_px'],-p['condition_peak_px'])):
        if p['task'] in used or p['eef_last_px']<10 or p['eef_last_m']<.035:
            continue
        clips=[window(cf[i],0) for i in p['branches']]
        if not all(np.all((x['arm'][[0,16]]>=7)&(x['arm'][[0,16]]<=120)) for x in clips):continue
        # Require a textured start region and a GT track with signed separation.
        tracks=[track(x['views'][VIEWS[0]],x['arm'][0]) for x in clips]
        if any(t is None for t in tracks):continue
        measured=np.asarray(tracks[0])-tracks[1]
        target=(clips[0]['arm'][-1]-clips[0]['arm'][0])-(clips[1]['arm'][-1]-clips[1]['arm'][0])
        if cos(measured,target)<.5 or float(measured@target/(target@target))<.2:continue
        probes.append(p);used.add(p['task'])
        if len(probes)==6:break
    assert len(probes)==6,'Fewer than six independently trackable Train probes.'
    prefix=probes if budget==SMOKE_STEPS else []
    draws=prefix+shuffled(rng,2*budget-len(prefix),pairs)
    one=shuffled(rng,2*budget,sorted(cf))
    ex=shuffled(rng,2*budget,sorted(experts))
    picks={}
    for key,row in experts.items():
        with h5py.File(row['path'],'r') as f:picks[key]=f['valid_window_starts'][:]
    schedule=[]
    for step in range(budget):
        jj=2*step
        samples=[]
        for i in one[jj:jj+2]:
            samples.append(dict(row=cf[i],anchor=int(rng.integers(113))))
        for i in ex[jj:jj+2]:
            samples.append(dict(row=experts[i],anchor=int(rng.choice(picks[i]))))
        pair_slots=[dict(pair=p,rows=[cf[i] for i in p['branches']]) for p in draws[jj:jj+2]]
        schedule.append(dict(step=step+1,pairs=pair_slots,samples=samples))
    write_json('schedule.json',dict(steps=budget,probes=[dict(pair=p,rows=[cf[i] for i in p['branches']]) for p in probes],
        protocol=dict(lr=LR,fm_denominator=8,b1_denominator=2,lambda_b1=1.,sigma_gate=.7,
                      text=[''],text_cfg=1.,dropout=0.,active_layers=15,qv_lora_layers=30,rank=16,seed=SEED,
                      schedule='Cosine LR floor 0.1 of start, on the original 2000-step clock',gate=GATE),draws=schedule),out)


class Fit:
    native_forward=Experiment.forward

    def __init__(self,root,device,with_consumer=False):
        self.dev=torch.device(device)
        self.rt,opts=load_producer(device,root/'load'/str(device).replace(':','_'))
        self.pipe=self.rt.pipeline
        torch.manual_seed(733)
        self.lora=adapters(self.pipe)
        torch.manual_seed(731)
        self.mod=SpatialInjector().to(self.dev)
        self.assets=self.pipe.visual_tower.frontend.reference_assets
        self.assets.vae.eval().requires_grad_(False)
        self.text=self.assets.encode_text(('',),device=self.dev,dtype=torch.bfloat16).detach()
        self.params=[*self.mod.parameters(),*self.lora.parameters()]
        assert {id(p) for p in self.pipe.parameters() if p.requires_grad}=={id(p) for p in self.lora.parameters()}
        assert len(self.lora)==60 and len(self.mod.output)==15
        self.comp=frozen_consumer(self.rt,opts,'cuda:1') if with_consumer else None
        if self.comp is not None:
            assert not any(p.requires_grad for p in self.comp.runtime.pipeline.parameters())
        self.opt=torch.optim.AdamW([dict(params=self.mod.parameters(),lr=LR[0]),dict(params=self.lora.parameters(),lr=LR[1])],
                                   weight_decay=.01)

    @torch.no_grad()
    def sample(self,entry):
        d=window(entry['row'],entry['anchor'])
        p=self.pipe.canonicalize({n:torch.from_numpy(d['views'][k]) for n,k in zip(self.rt.config.data.camera_names,VIEWS,strict=True)})
        z=self.assets.encode_video(p.video.to(self.dev),placements=p.placements,reset_cache=True).detach().clone()
        assert z.shape==(1,48,5,8,16)
        def tensor(k,dtype,part=slice(None)):
            return torch.as_tensor(d[k][part],device=self.dev,dtype=dtype)[None]
        sig=Motion(tensor('masks',torch.bool),tensor('arm',torch.float32,slice(1,None)),
                   tensor('obj',torch.float32,slice(1,None)),tensor('interacting',torch.bool,slice(1,None)))
        return d,(z,torch.as_tensor(d['q'],device=self.dev,dtype=torch.float32),sig)

    def forward(self,sample,seed):
        z,_,_=sample
        def spatial(rt,mod,signal,_):
            return inject_spatial(rt,mod,z[:,:,0,:,:8],signal)
        with patch.object(sibling,'intervention',spatial):
            return self.native_forward(sample,seed)

    def batch(self,entries,seed,paired):
        samples=[self.sample(e)[1] for e in entries]
        outputs=[self.forward(s,seed if paired else seed+i) for i,s in enumerate(samples)]
        loss=sum(x[0] for x in outputs)/8
        cf_raw=loss.new_zeros(())
        applied=False
        if paired:
            a,b=outputs
            assert torch.equal(samples[0][0][:,:,:1],samples[1][0][:,:,:1]) and torch.equal(samples[0][1],samples[1][1])
            assert torch.equal(a[4]['eps'],b[4]['eps']) and torch.equal(a[4]['t'],b[4]['t']) and a[3]==b[3]
            applied=a[3]>=.7
            if applied:
                cf_raw=((a[1]-b[1])-(a[2]-b[2])).square().mean()
                loss=loss+cf_raw/2
        loss.backward()
        return dict(fm=[float(o[0].detach()) for o in outputs],b1=float(cf_raw.detach()),b1_active=applied,
                    sigma=[float(o[3]) for o in outputs],intervals=[[e['row']['source'],e['row']['episode'],e['anchor']] for e in entries])

    def checkpoint(self,out,step):
        path=out/f'checkpoint_{step:04d}.pt'
        tmp=path.with_suffix('.tmp')
        torch.save(dict(step=step,injector=self.mod.state_dict(),video_qv=self.lora.state_dict(),optimizer=self.opt.state_dict()),tmp)
        os.link(tmp,path);tmp.unlink()

    def restore(self,path,optimizer=False):
        state=torch.load(path,weights_only=True,map_location='cpu')
        self.mod.load_state_dict(state['injector'],strict=True)
        self.lora.load_state_dict(state['video_qv'],strict=True)
        if optimizer:self.opt.load_state_dict(state['optimizer'])
        return int(state['step'])


def projection(pred,ref):
    a=np.asarray(pred).ravel();b=np.asarray(ref).ravel()
    return dict(cos=cos(a,b),response=float(a@b/max(float(b@b),1e-12)))


def external_flow(generated,truth,uv0):
    yy,xx=np.mgrid[:128,:128]
    roi=(xx-uv0[0])**2+(yy-uv0[1])**2<16**2
    predicted=[];actual=[]
    for t in (4,8,12,16):
        a,b=[flow(v[:,:,:128],t) for v in generated]
        c,d=[flow(v[:,:,:128],t) for v in truth]
        target=c-d
        good=roi & (np.linalg.norm(target,axis=-1)>=1)
        if good.sum()>=10:
            predicted.extend((a-b)[good]);actual.extend(target[good])
    return dict(**projection(predicted,actual),vector_count=len(actual))


@torch.no_grad()
def evaluate(out,stage):
    config=read(out/'schedule.json')
    fit=Fit(out,'cuda:0',with_consumer=True)
    if stage:
        assert fit.restore(out/f'checkpoint_{stage:04d}.pt')==stage
    results=[]
    base=out/f'probe_{stage:04d}'
    base.mkdir(exist_ok=False)
    for item in config['probes']:
        p=item['pair']
        test=[fit.sample(dict(row=e,anchor=0)) for e in item['rows']]
        gt=[];rgb=[];pred=[];weights=[];noise_hash=[]
        assert all(np.array_equal(test[0][0]['views'][k][0],test[1][0]['views'][k][0]) for k in VIEWS)
        assert torch.equal(test[0][1][0][:,:,:1],test[1][1][0][:,:,:1])
        obs=observation(test[0][0]['q'],test[0][0]['views'])
        for d,(z,_,m) in test:
            first=z[:,:,0,:,:8]
            rep=fit.mod(first,m)
            norms=[float(head(rep).float().norm()) for head in fit.mod.output]
            orig=dual.denoise_video_action
            draw=[]
            def denoise(prepared,**kwargs):
                if kwargs['requested']==frozenset({PolicyOutputModality.VIDEO}) and not kwargs['supplied']:
                    previous=kwargs['predict']
                    def predict(state,cache):
                        if not draw:
                            initial=state.noisy_video[:,:,-4:].contiguous().view(torch.uint8).cpu().numpy()
                            draw.append(sha256(initial.tobytes()).hexdigest())
                        return previous(state,cache)
                    kwargs['predict']=predict
                return orig(prepared,**kwargs)
            with parametrize.cached(),inject_spatial(fit.rt,fit.mod,first,m) as stats, \
                    patch.object(native,'SEED',SEED),patch.object(dual,'denoise_video_action',denoise):
                rec=native.block(fit.rt,fit.comp,p['context'],'empty',obs)
            assert stats['calls']==20 and stats['wrist_max']==stats['untouched_max']==0.
            assert len(draw)==1
            noise_hash.append(draw[0])
            gt.append(np.concatenate([d['views'][k] for k in VIEWS],axis=2))
            rgb.append(native.decoded(fit.rt,rec))
            pred.append(rec['actions'])
            weights.append(dict(layer_l2=norms,**stats))
        assert noise_hash[0]==noise_hash[1],noise_hash
        gt=np.asarray(gt);rgb=np.asarray(rgb)
        true_actions=[c[0]['actions'] for c in test];arm=np.asarray([c[0]['arm'] for c in test])
        p_actions=[a[:,:3].sum(0) for a in pred];t_actions=[a[:,:3].sum(0) for a in true_actions]
        a=projection(p_actions[0]-p_actions[1],t_actions[0]-t_actions[1])
        v=external_flow(rgb,gt,arm[0,0])
        finger=pixel_metrics(rgb[:,:,:,:128],gt[:,:,:,:128],arm,False)
        wrist=wrist_response(rgb,gt)
        wrist_proj=float(np.average([r['response'] for r in wrist],weights=[r['pixels'] for r in wrist])) if wrist else None
        passed=(a['cos']>=GATE['action_cos'] and a['response']>=GATE['action_fraction'] and
                v['vector_count']>0 and v['cos']>=GATE['external_cos'] and v['response']>=GATE['external_fraction'] and
                wrist_proj is not None and wrist_proj>GATE['wrist_fraction'])
        tag=f"{p['context']}_{p['branches'][0]}_{p['branches'][1]}"
        montage(base,tag,gt,rgb)
        np.savez_compressed(base/f'{tag}.npz',generated=rgb,gt=gt,arm=arm,actions=np.asarray(pred),gt_actions=np.asarray(true_actions),
                            guidance=np.asarray([x[0]['interacting'] for x in test]),object_uv=np.asarray([x[0]['obj'] for x in test]))
        item=dict(pair=p,pass_gate=bool(passed),action=a,external_flow=v,external_appearance=finger,
                  wrist_flow=wrist,wrist_projection=wrist_proj,residual=weights,initial_noise_sha256=noise_hash[0],
                  branch_own_action_cos=[cos(x,y) for x,y in zip(p_actions,t_actions,strict=True)],
                  montage=str(base/f'pair_{tag}.jpg'))
        results.append(item)
        print('probe',stage,p['context'],a,v,wrist_proj,bool(passed),flush=True)
    write_json('metrics.json',results,base)


def train(out,budget):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==4 and budget in (SMOKE_STEPS,BASE_STEPS)
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo',timeout=timedelta(minutes=15))
    try:
        fit=Fit(out,f'cuda:{rank}')
        plan=read(out/'schedule.json')['draws']
        assert len(plan)==budget
        existing=sorted(out.glob('checkpoint_*.pt'))
        start=fit.restore(existing[-1],optimizer=True) if existing else 0
        with (out/f'train_rank{rank}_{time.time_ns()}.jsonl').open('x',buffering=1) as log:
            for row in plan[start:]:
                step=row['step'];timer=time.monotonic()
                fit.opt.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats(fit.dev)
                if rank<2:
                    entries=[dict(row=x,anchor=0) for x in row['pairs'][rank]['rows']]
                else:
                    i=2*(rank-2);entries=row['samples'][i:i+2]
                with patch.object(dist,'is_initialized',return_value=False):
                    stats=fit.batch(entries,17001+step*17+rank*3,paired=rank<2)
                shapes=[p.numel() for p in fit.params]
                reduced=torch.cat([p.grad.detach().reshape(-1) for p in fit.params]).cpu()
                dist.all_reduce(reduced,op=dist.ReduceOp.SUM)
                for p,g in zip(fit.params,reduced.to(fit.dev).split(shapes),strict=True):p.grad=g.view_as(p)
                grad=float(torch.nn.utils.clip_grad_norm_(fit.params,1.,error_if_nonfinite=True))
                multiplier=.1+.9*(1+math.cos(math.pi*(step-1)/BASE_STEPS))*.5
                for group,lr in zip(fit.opt.param_groups,LR,strict=True):group['lr']=lr*multiplier
                fit.opt.step()
                log.write(json.dumps(dict(**stats,step=step,grad_pre_clip=grad,seconds=time.monotonic()-timer,
                     lr=[lr*multiplier for lr in LR],peak_GiB=torch.cuda.max_memory_allocated(fit.dev)/2**30),allow_nan=False)+'\n')
                if step%500==0 or step==budget:
                    if rank==0:fit.checkpoint(out,step)
                    dist.barrier()
    finally:
        dist.destroy_process_group()


def decide(out):
    baseline=read(out/'probe_0000/metrics.json');after=read(out/f'probe_{SMOKE_STEPS:04d}/metrics.json')
    assert len(baseline)==len(after)==GATE['min_pairs']
    stats=[]
    for rank in range(4):
        logs=sorted(out.glob(f'train_rank{rank}_*.jsonl'))
        all_steps={j['step']:j for f in logs for j in map(json.loads,f.open())}
        assert sorted(all_steps)==list(range(1,SMOKE_STEPS+1))
        stats.extend(all_steps.values())
    early=[j['b1'] for j in stats if j['step']<=SMOKE_STEPS//2 and j['b1_active']]
    late=[j['b1'] for j in stats if j['step']>SMOKE_STEPS//2 and j['b1_active']]
    stable=bool(early and late and np.isfinite(early+late).all() and np.median(late)<=GATE['max_loss_ratio']*np.median(early))
    success=sum(r['pass_gate'] for r in after)
    result=dict(admitted=bool(stable and success>=GATE['min_passed']),passed=success,probes=len(after),
                active_b1_early=len(early),active_b1_late=len(late),early_b1_median=float(np.median(early)) if early else None,
                late_b1_median=float(np.median(late)) if late else None,b1_stable=stable,
                early_fm=float(np.mean([j['fm'] for j in stats if j['step']==1])),
                late_fm=float(np.mean([j['fm'] for j in stats if j['step']==SMOKE_STEPS])),
                med_response_before=float(np.median([p['action']['response'] for p in baseline])),
                med_response_after=float(np.median([p['action']['response'] for p in after])),
                max_memory_GiB=max(j['peak_GiB'] for j in stats),gate=GATE)
    write_json('gate.json',result,out)
    print(result,flush=True)
    assert result['admitted'],'Short-run spatial condition gate failed; formal training stays stopped.'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('phase',choices=('setup','probe','train','gate'))
    p.add_argument('--steps',type=int,default=SMOKE_STEPS)
    p.add_argument('--step',type=int,default=0)
    args=p.parse_args()
    root=args.data.resolve();out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.phase=='setup':
        if args.steps==BASE_STEPS:
            assert read(out.parent/'smoke_80/gate.json')['admitted']
        make_schedule(root,out,args.steps)
    elif args.phase=='probe':evaluate(out,args.step)
    elif args.phase=='train':train(out,args.steps)
    else:decide(out)
