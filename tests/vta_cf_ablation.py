"""Matched sibling objectives using the original B forward, generator, adapter and optimizer."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils import parametrize

from open_wam.evals.libero_policy_runtime import load_libero_policy_runtime
from open_wam.evals.libero_policy_composition import ActionConsumerLoadOptions,load_video_action_composition
from open_wam.models.common.flow_supervision import masked_video_flow_match_loss
from idm_book_data import VIEWS, Demo
import run_vta_val_baseline as native
import vta_sibling_probe as sibling
from vta_cf_ablation_data import SINGLE, PREVIOUS, save, verify_split, motion
from vta_tracks_data import Tracks, cos, VAL_BOOK
from train_vta_tracks import adapters
from eval_vta_tracks import relative_response
from visualize_vta_track_pairs import wrist_response


def runtime():
    opt=replace(native.producer_options(),set_overrides=('inference.guidance_scale=1.0','training.enabled_objectives=[latent]'))
    rt=load_libero_policy_runtime(opt)
    consumer=ActionConsumerLoadOptions(config=native.IDM/'resolved_config.yaml',checkpoint=native.IDM/'model_state.pt',
        set_overrides=('backbone.load_text_conditioning=false',),runtime_device='cuda:1',action_device='cuda:1',frontend_device='cuda:1')
    comp=load_video_action_composition(primary_runtime=rt,primary_options=opt,consumer_options=consumer)
    for r in (rt,comp.runtime):r.pipeline.eval().requires_grad_(False)
    assert rt.config.inference.video_num_inference_steps==20 and rt.config.inference.guidance_scale==1
    return rt,comp

class Experiment:
    encoder_parameters = 2768

    def __init__(self,folder,phase,arm):
        self.root=folder;self.phase=phase;self.arm=arm;self.out=folder/phase/arm
        self.out.mkdir(parents=True,exist_ok=True)
        self.rt,self.comp=runtime();self.dev=self.rt.runtime_device
        self.db=Tracks();verify_split(self.db);self.cache={}
        self.train=([SINGLE] if phase=='single' else json.loads((folder/'manifest.json').read_text())['train'])
        self.val=[] if phase=='single' else json.loads((folder/'manifest.json').read_text())['val']
        assets=self.rt.pipeline.visual_tower.frontend.reference_assets
        with torch.no_grad():
            self.text=assets.encode_text(("",),device=self.dev,dtype=torch.bfloat16).detach().clone()
        assert self.text.shape==(1,512,4096)
        torch.manual_seed(733);self.lora=adapters(self.rt.pipeline)
        torch.manual_seed(731);self.mod=sibling.TokenInjector().to(self.dev)
        self.encoder=list(self.mod.parameters());self.adapter=list(self.lora.parameters());self.params=self.encoder+self.adapter
        assert sum(p.numel() for p in self.encoder)==self.encoder_parameters and len(self.lora)==60
        assert {id(p) for p in self.rt.pipeline.parameters() if p.requires_grad}=={id(p) for p in self.adapter}
        assert not any(p.requires_grad for p in self.comp.runtime.pipeline.parameters())
        self.opt=torch.optim.AdamW([dict(params=self.encoder,lr=1e-4),dict(params=self.adapter,lr=3e-5)],weight_decay=.01)
        self.accum=1 if phase=='single' else 4;self.steps=500 if phase=='single' else 2000
        self.cksteps=({0,100,150,250,500} if phase=='single' else {0,500,1000,1500,2000})
        g=np.random.default_rng(7331)
        self.order=np.concatenate([g.permutation(len(self.train)) for _ in range((self.steps*self.accum)//len(self.train)+1)])
        self.base_audit=None

    def inputs(self,item):
        ctx=item['context']
        if ctx in self.cache:return self.cache[ctx]
        split='train' if item in self.train else 'val'
        assert ctx in self.db.splits[split]['contexts'] and all(e in self.db.splits[split]['samples'] for e in item['ids'])
        clips=[self.db.clip('cf',item['task'],e,0) for e in item['ids']];samples=[]
        assert all(np.array_equal(clips[0][2][k][0],clips[1][2][k][0]) for k in VIEWS)
        with torch.no_grad():
            for q,a,v in clips:
                pack=self.rt.pipeline.canonicalize({n:torch.from_numpy(v[k]) for n,k in zip(self.rt.config.data.camera_names,VIEWS,strict=True)})
                z=self.rt.pipeline.visual_tower.frontend.reference_assets.encode_video(pack.video.to(self.dev),placements=pack.placements,reset_cache=True).detach().clone()
                assert tuple(z.shape)==(1,48,5,8,16)
                samples.append((z,torch.from_numpy(q[0]).to(self.dev),self.db.uv(item['task'],q[:,:3])))
        assert torch.equal(samples[0][0][:,:,:1],samples[1][0][:,:,:1]) and torch.equal(samples[0][1],samples[1][1])
        weights=torch.from_numpy(motion([c[2] for c in clips])[0]).to(self.dev)
        for v in weights.chunk(2,-1):torch.testing.assert_close(v.mean(),v.new_tensor(1.))
        self.cache[ctx]=clips,samples,weights
        return self.cache[ctx]

    def forward(self,sample,seed):
        art={}
        def capture(**kw):
            art.update(kw)
            return masked_video_flow_match_loss(**kw)
        with patch.object(sibling,'masked_video_flow_match_loss',capture):
            fm,draw=sibling.loss_for(self.rt,self.mod,'B',sample,self.text,seed)
        mask=art['future_loss_mask'];assert mask.flatten().tolist()==[0,1,1,1,1]
        t=art['timesteps'][:,1:]
        sig=art['scheduler'].sigma_for_timesteps(t)
        assert (sig==sig.flatten()[0]).all()
        return fm,art['flow_pred'][:,:,1:].float(),art['targets'][:,:,1:].float(),float(sig.flatten()[0]),draw,art['scheduler']

    def audit(self,samples):
        with torch.no_grad():
            _,_,_,_,_,sched=self.forward(samples[0],17001)
            idx=int(sched.sigmas.argmax());n=self.rt.config.training.video_num_train_timesteps
            seed=next(i for i in range(100000) if np.random.default_rng(i).integers(n)==idx)
            x=torch.tensor([3.],device=self.dev);eps=torch.tensor([-2.],device=self.dev)
            checks=[]
            for i in [idx,int(sched.sigmas.argmin()),len(sched.sigmas)//2]:
                t=sched.timesteps[i].to(self.dev);s=float(sched.sigmas[i]);actual=sched.add_noise(x,eps,t,t_dim=0)
                torch.testing.assert_close(actual,(1-s)*x+s*eps)
                torch.testing.assert_close(sched.training_target(x,eps,t),eps-x)
                checks.append([i,float(t),s,float(actual)])
            assert abs(checks[0][2]-1)<1e-6
        # Both flow paths must be differentiable, opposite, and the all-ones loss exactly equivalent.
        a=torch.tensor([.7,-1.1],device=self.dev,requires_grad=True)
        b=torch.tensor([.1,.3],device=self.dev,requires_grad=True)
        err=(a-b).square();w=torch.ones_like(err);uniform=err.mean();weighted=(err*w).sum()/w.sum()
        assert torch.equal(uniform,weighted)
        ga,gb=torch.autograd.grad(weighted,(a,b));assert torch.equal(ga,-gb) and ga.norm()>0
        self.pure_seed=seed
        if not (self.out/'audit.json').exists():
            save(self.out/'audit.json',dict(schedule=checks,pure_seed=seed,output_sign='epsilon - clean',noise_gate=.7,
                encoder_parameters=self.encoder_parameters,lora_parameters=sum(p.numel() for p in self.adapter),all_ones_loss_equal=True,
                future_mask=[0,1,1,1,1],camera_order=list(VIEWS),batch=2*self.accum,lambda_cf=1,
                validation_seeds=[173,271,409],baseline_gripper_follow='historical paired rule unchanged'))

    @torch.no_grad()
    def pure(self,samples):
        z,q,ua=samples[0];zb,_,ub=samples[1]
        # Hold *both* the packed clean teacher-forcing slots and the noisy slots identical.
        aa=self.forward((z,q,ua),self.pure_seed);bb=self.forward((z,q,ub),self.pure_seed)
        assert torch.equal(aa[4]['eps'],bb[4]['eps']) and aa[3]==bb[3]==1.
        diff=(aa[1]-bb[1]).flatten();eps=aa[4]['eps'][:,:,1:]
        # Same original target construction and dtype rounding as actual scheduler outputs.
        ta=aa[5].training_target(z[:,:,1:],eps,aa[4]['t'])
        tb=aa[5].training_target(zb[:,:,1:],eps,aa[4]['t'])
        gold=(ta.float()-tb.float()).flatten();d=diff@gold
        tok=[self.mod(torch.as_tensor(uv,device=self.dev,dtype=torch.float32)) for uv in (ua,ub)]
        return dict(sigma=aa[3],flow_diff=float(diff.norm()),gt_norm=float(gold.norm()),
            cos=float(d/(diff.norm()*gold.norm()).clamp_min(1e-12)),response=float(d/(gold@gold).clamp_min(1e-12)),
            token_norm=[float(t.norm()) for t in tok],token_delta=float((tok[0]-tok[1]).norm()))

    def objectives(self,samples,motion_weight,seed,measure_param=False,training=True):
        results=[]
        for sample in samples:
            v=self.forward(sample,seed)
            # Preserve original B's two independent, half-loss backwards in B0.
            if training and self.arm=='B0':(v[0]*(.5/self.accum)).backward()
            results.append(v)
        a,b=results
        assert torch.equal(a[4]['eps'],b[4]['eps']) and torch.equal(a[4]['t'],b[4]['t']) and a[3]==b[3]
        delta=(a[1]-b[1])-(a[2]-b[2]);sq=delta.square()
        w=motion_weight.expand_as(sq);cf=sq.mean();mc=(sq*w).sum()/w.sum()
        gate=float(a[3]>=.7 and self.arm!='B0')
        fm=(a[0]+b[0])*.5; term=(mc if self.arm=='B2' else cf)*gate
        out_grad=(2/sq.numel())*delta.detach()*(w if self.arm=='B2' else 1)*gate
        parts=None
        if training and self.arm!='B0':
            ((fm+term)/self.accum).backward()
            if measure_param and gate:
                # Compiled attention donates buffers on backward. Recompute the identical
                # stochastic draw for attribution without retaining or retraversing its graph.
                aa=self.forward(samples[0],seed);bb=self.forward(samples[1],seed)
                assert torch.equal(a[4]['eps'],aa[4]['eps']) and torch.equal(b[4]['eps'],bb[4]['eps'])
                err=((aa[1]-bb[1])-(aa[2]-bb[2])).square()
                standalone=(err*w).sum()/w.sum() if self.arm=='B2' else err.mean()
                torch.testing.assert_close(standalone.detach(),term.detach(),rtol=1e-5,atol=1e-6)
                parts=[g.detach() for g in torch.autograd.grad(standalone/self.accum,self.params)]
        return dict(fm=float(fm.detach()),cf=float(cf.detach()),motion_cf=float(mc.detach()),weighted_cf=float(term.detach()),
            sigma=a[3],cf_pair_flow_gradient_norm=float(out_grad.norm())*2**.5),parts

    @torch.no_grad()
    def evaluate_one(self,pair,step,seed,split,flow_seeds):
        pair_directory=pair.get('eval_key',f"ctx{pair['context']}")
        folder=self.out/f'eval_{step:04d}'/f'seed{seed}'/split/pair_directory
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'metrics.json').exists():return json.loads((folder/'metrics.json').read_text())
        clips,samples,w=self.inputs(pair);timer=[];block=native.block
        def measured(*args,**kwargs):
            ret=block(*args,**kwargs);timer.append([ret[k] for k in ('VTA','A','total')]);return ret
        with patch.object(native,'SEED',seed),patch.object(native,'block',measured):
            r=sibling.generated(self.rt,self.comp,self.mod,'B',clips,samples,folder,'images',pair['context'])
        path=folder/'images/videos.npz'
        with np.load(path) as f:
            p=f['actions'][:,:,:3].sum(1);gt=f['gt_actions'][:,:,:3].sum(1)
            cross=[cos(x,y) for x,y in zip(p,gt[::-1])];r['wrist_flow']=wrist_response(f['generated'],f['gt'])
        r.update(task=pair['task'],context=pair['context'],ids=pair['ids'],seed=seed,step=step,cross_cos=cross,
            gt_between=cos(*gt),follow=bool(r['direction_cos']>=.5 and r['response']>=.25 and np.all(np.array(r['own_cos'])>cross)),
            pure=self.pure(samples),seconds=timer,montage=str(folder/f"images/pair_{pair['context']}.jpg"))
        if flow_seeds:
            data=[self.objectives(samples,w,s,training=False)[0] for s in flow_seeds]
            r['fixed_loss']={k:float(np.mean([d[k] for d in data])) for k in ('fm','cf','motion_cf','weighted_cf')}
        save(folder/'metrics.json',r)
        return r

    def evaluation(self,step):
        if self.phase=='single':
            pairs=[('train',self.train)]
            seeds=(173,271,409) if step in (150,500) else (173,)
        else:
            full=step in self.cksteps
            pairs=[('train',self.train),('val',self.val)] if full else [('train',[self.train[0]])]
            seeds=(173,271,409) if step==self.steps else (173,)
        for seed in seeds:
            for split,items in pairs:
                for item in items:
                    fs=(range(73000,73008) if self.phase=='single' else (73000,73001)) if seed==173 else ()
                    self.evaluate_one(item,step,seed,split,fs)

    def closed(self):
        folder=self.out/'closed';folder.mkdir(exist_ok=True)
        plan=native.ValPlanner.plan
        rows=[]
        for ep in VAL_BOOK:
            uv=self.db.uv(9,Demo(ep).proprio[:,:3])
            def conditioned(pl,req):
                idx=np.minimum(req.end+np.arange(17),len(uv)-1)
                with parametrize.cached(),sibling.intervention(self.rt,self.mod,uv[idx],'B'):
                    return plan(pl,req)
            with patch.object(native,'OUT',folder),patch.object(native.ValPlanner,'plan',conditioned):native.live(self.rt,self.comp,ep,'empty')
            sim=json.loads((folder/f'empty/sim_{ep}_empty.json').read_text())
            c=json.loads((folder/f'empty/contact_{ep}_empty.json').read_text())
            rows.append(dict(demo=ep,grasp=c['grasped'],place=sim['summary']['task_success'],steps=sim['steps'],
                height_cm=100*sim['summary']['max_lift_m'],collision=c['collision']))
        if not (folder/'metrics.json').exists():save(folder/'metrics.json',rows)

    def run(self):
        first=self.inputs(self.train[0]);self.audit(first[1])
        start=time.monotonic()
        def store(step):
            p=self.out/f'checkpoint_{step:04d}.pt'
            with p.open('xb') as f:torch.save(dict(step=step,injector=self.mod.state_dict(),video_qv=self.lora.state_dict(),
                optimizer=self.opt.state_dict(),official=str(native.VTA),phase=self.phase,objective=self.arm),f)
        ckpts=sorted(self.out.glob('checkpoint_*.pt'))
        if ckpts:
            ck=torch.load(ckpts[-1],weights_only=True,map_location=self.dev)
            self.mod.load_state_dict(ck['injector']);self.lora.load_state_dict(ck['video_qv']);self.opt.load_state_dict(ck['optimizer'])
            first_step=int(ck['step']);del ck
        else:
            first_step=0;store(0)
        self.evaluation(first_step)
        logpath=self.out/f'updates_from_{first_step:04d}_{time.time_ns()}.jsonl'
        with logpath.open('x',buffering=1) as log:
            for step in range(first_step+1,self.steps+1):
                self.opt.zero_grad(set_to_none=True);stats=[];extra=None
                diagnostics=(step==1 or step%100==0 or (self.phase=='single' and step in (150,250)))
                torch.cuda.synchronize(self.dev);tic=time.monotonic()
                torch.cuda.reset_peak_memory_stats(self.dev)
                for micro in range(self.accum):
                    slot=(step-1)*self.accum+micro;pair=self.train[self.order[slot]]
                    _,samples,w=self.inputs(pair);seed=17001+slot
                    value,parts=self.objectives(samples,w,seed,measure_param=diagnostics)
                    if parts:
                        if extra is None:extra=parts
                        else:
                            for total,g in zip(extra,parts):total.add_(g)
                    stats.append(dict(**value,context=pair['context'],seed=seed))
                norms=lambda gs:float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in gs])))
                grads=[p.grad for p in self.params];split=len(self.encoder)
                assert all(g is not None for g in grads)
                gnorm=[norms(grads[:split]),norms(grads[split:])]
                decomp=None
                if diagnostics:
                    if extra is None:decomp={'cf':[0.,0.],'fm':gnorm}
                    else:
                        decomp={'cf':[norms(extra[:split]),norms(extra[split:])],
                                'fm':[norms([g1-g2 for g1,g2 in zip(gp,cp)]) for gp,cp in ((grads[:split],extra[:split]),(grads[split:],extra[split:]))]}
                scale=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
                if step==1:assert self.mod.output.weight.grad.abs().max()>0
                self.opt.step();torch.cuda.synchronize(self.dev)
                rec=dict(step=step,pairs=stats,grad_encoder=gnorm[0],grad_lora=gnorm[1],grad_preclip=float(scale),
                    parameter_gradient_components=decomp,seconds=time.monotonic()-tic,
                    peak_gib=torch.cuda.max_memory_allocated(self.dev)/2**30)
                log.write(json.dumps(rec,allow_nan=False)+'\n')
                if step in self.cksteps:store(step)
                if (self.out/'pause.request').is_file():
                    if step not in self.cksteps:store(step)
                    save(self.out/f'paused_{step:04d}.json',dict(optimizer_updates=step))
                    self.db.close()
                    return
                if step in self.cksteps or step%100==0:self.evaluation(step)
        if self.phase=='multi':self.closed()
        self.db.close()
        if not (self.out/'done.json').exists():save(self.out/'done.json',dict(steps=self.steps,last_run_seconds=time.monotonic()-start,accumulation=self.accum))
        print('completed',self.phase,self.arm,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('phase',choices=('single','multi'))
    ap.add_argument('arm',choices=('B0','B1','B2'));args=ap.parse_args()
    Experiment(args.folder,args.phase,args.arm).run()
