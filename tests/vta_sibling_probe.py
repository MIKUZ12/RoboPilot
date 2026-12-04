"""Two independent, parameter-matched training arms on a single verified Train fork."""
from contextlib import contextmanager, ExitStack, nullcontext
import json
import math
import time
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from open_wam.models.policy_variants import PolicyTrainBatch
from open_wam.models.policy_variants.dual_expert import packed_training,dual_stream_execution,batch_execution
from open_wam.models.common.flow_supervision import masked_video_flow_match_loss
from idm_book_data import write_json,VIEWS
from eval_vta_tracks import observation,pixel_metrics,relative_response,montage
from train_vta_tracks import gaussian,adapters
from test_vta_trajectory_injector import TrajectoryInjector,inject
from vta_tracks_data import Tracks,OUT,cos
import run_vta_val_baseline as native


def trajectory_features(uv):
    pos=(uv+.5)/128.
    xy=torch.cat([pos[1:]*2-1,(pos[1:]-pos[:-1])*2],-1)
    f=torch.tensor([1,2,4,8],device=uv.device)
    wave=xy[...,None]*f*math.pi
    t=torch.arange(1,17,device=uv.device)[:,None]*f[:2]*math.pi/16
    return torch.cat([wave.sin().flatten(1),wave.cos().flatten(1),t.sin(),t.cos()],-1)


class TokenInjector(nn.Module):
    """Factorized 4096-D output projection with a fixed orthogonal output basis."""
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(36,32),nn.SiLU())
        self.output=nn.Linear(32,48)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        g=torch.Generator().manual_seed(174)
        basis=torch.linalg.qr(torch.randn(4096,48,generator=g),mode='reduced').Q.T.contiguous()
        self.register_buffer("basis",basis*math.sqrt(4096/48))

    def forward(self,uv):
        return (self.output(self.features(trajectory_features(uv)))@self.basis)[None]


@contextmanager
def intervention(rt,module,uv,arm):
    tower=rt.pipeline.visual_tower
    if arm=='A':
        with inject(module,gaussian(uv[1:],rt.runtime_device),tower) as stats:yield stats
        return
    x=None if uv is None else torch.as_tensor(uv,device=rt.runtime_device,dtype=torch.float32)
    original=dual_stream_execution.prepare_packed_video_inputs
    stats={'calls':0}
    def wrap(**kw):
        if kw['visual_tower'] is tower:
            text=kw['text_context']
            assert text.ndim==3 and text.shape[1]>=512 and text.shape[-1]==4096
            if x is not None:
                kw['text_context']=torch.cat((text[:,:16]+module(x).to(text),text[:,16:]),dim=1)
            stats['calls']+=1
        return original(**kw)
    with ExitStack() as stack:
        for owner in (dual_stream_execution,batch_execution):
            stack.enter_context(patch.object(owner,'prepare_packed_video_inputs',wrap))
        yield stats


def loss_for(rt,module,arm,sample,text,seed):
    z,q,uv=sample
    n=rt.config.training.video_num_train_timesteps
    idx=int(np.random.default_rng(seed).integers(n))
    torch.manual_seed(seed)
    captured={}
    build=packed_training.build_video_flow_match_train_artifacts
    random_like=torch.randn_like
    def video_noise(video_latents,**kw):
        def draw(x,*args,**kwargs):
            noise=random_like(x,*args,**kwargs)
            if 'eps' not in captured:
                assert x.shape==video_latents.shape
                captured['eps']=noise.detach()
            return noise
        kw['timestep_ids']=torch.full((1,video_latents.shape[2]),idx,device=z.device,dtype=torch.long)
        with patch.object(torch,'randn_like',draw):
            art=build(video_latents,**kw)
        captured['t']=art.timesteps.detach()
        return art
    dummy=z.new_zeros(1,16,7,dtype=torch.float32)
    batch=PolicyTrainBatch(actions=dummy,action_mask=torch.ones_like(dummy),state=q[None,None],
        extra=dict(condition_latents=z[:,:,:1],task_text=("",),proprio_context_frames=q[None,None].expand(1,4,-1),
                   metadata=dict(sampled_chunk_size=4,sampled_window_size=30,history_frames=1,chunk_origin_frame=0)))
    with patch.object(packed_training,'build_video_flow_match_train_artifacts',video_noise),intervention(rt,module,uv,arm) as stats,torch.autocast('cuda',dtype=torch.bfloat16):
        result=rt.pipeline.forward_train_from_latents(z[:,:,1:],batch,text_context=text)
        art=result.policy_output.decoder_artifacts.payload.video
        assert art.future_loss_mask.flatten().tolist()==[0.,1.,1.,1.,1.] and stats['calls']==1
        value=masked_video_flow_match_loss(flow_pred=art.flow_pred,targets=art.targets,timesteps=art.timesteps,
                                           scheduler=art.scheduler,future_loss_mask=art.future_loss_mask)
    return value,captured


def paired_loss(rt,module,arm,samples,text,seed,backward):
    refs=None;values=[]
    for sample in samples:
        value,draw=loss_for(rt,module,arm,sample,text,seed)
        if refs is not None:
            assert torch.equal(refs['eps'],draw['eps']) and torch.equal(refs['t'],draw['t'])
        refs=draw
        if backward:(value*.5).backward()
        values.append(float(value.detach()))
    return values


@torch.no_grad()
def generated(rt,comp,module,arm,clips,samples,folder,tag,ep):
    scene=observation(clips[0][0][0],clips[0][2]);recs=[]
    with parametrize.cached():
        ref=native.block(rt,comp,ep,'empty',scene)['pred'].clone() if tag=='before' else None
        for _,_,uv in samples:
            with intervention(rt,module,uv,arm) as stats:
                rec=native.block(rt,comp,ep,'empty',scene)
            assert stats['calls']==20,stats
            recs.append(rec)
    diff=None if ref is None else max(float((r['pred']-ref).abs().max()) for r in recs)
    if diff is not None:assert diff==0,diff
    frames=np.stack([native.decoded(rt,r) for r in recs]);acts=np.stack([r['actions'] for r in recs])
    gt=np.stack([np.concatenate([v[k] for k in VIEWS],axis=2) for q,a,v in clips])
    real=np.stack([a for q,a,v in clips]);uv=np.stack([u for z,q,u in samples])
    a=acts[:,:,:3].sum(1);b=real[:,:,:3].sum(1)
    ext=pixel_metrics(frames[:,:,:,:128],gt[:,:,:,:128],uv,False)
    wrist=pixel_metrics(frames[:,:,:,128:],gt[:,:,:,128:],uv,True)
    sub=folder/tag;sub.mkdir(exist_ok=True)
    montage(sub,ep,gt,frames)
    np.savez_compressed(sub/'videos.npz',generated=frames,gt=gt,uv=uv,actions=acts,gt_actions=real)
    return dict(direction_cos=cos(a[0]-a[1],b[0]-b[1]),response=relative_response(a[0]-a[1],b[0]-b[1]),
                own_cos=[cos(p,t) for p,t in zip(a,b)],between=cos(*a),external=ext,wrist=wrist,latent_max_vs_base=diff)


@torch.no_grad()
def val_norms(rt,module,db):
    rows=[];dev=rt.runtime_device
    for item in json.loads((OUT/'panel.json').read_text())['pairs']:
        data=[torch.load(OUT/f'val_flow_inputs/{ep}.pt',weights_only=True,map_location='cpu') for ep in item['ids']]
        z=[v['z'][:,:,-4:,:,:8].to(dev).float() for v in data]
        d=[module(gaussian(db.uv(item['task'],v['q'].numpy()[1:,:3]),dev)).float() for v in data]
        eps=torch.randn(z[0].shape,device=dev,generator=torch.Generator(device=dev).manual_seed(173))
        for sigma in (.1,.9):
            norms=[((1-sigma)*x+sigma*eps).norm().item() for x in z];dn=[v.norm().item() for v in d]
            rows.append(dict(context=item['context'],sigma=sigma,absolute=dn,z=norms,
                relative=(np.array(dn)/norms).tolist(),fork_relative=float((d[0]-d[1]).norm().item()/np.mean(norms))))
    return rows


def run(folder,arm,rt,comp):
    start=time.monotonic();target=folder/arm;target.mkdir(exist_ok=False)
    pair=json.loads((folder/'pair.json').read_text());task=pair['task']
    db=Tracks();assert all(e in db.splits['train']['samples'] for e in pair['ids'])
    clips=[db.clip('cf',task,e,0) for e in pair['ids']];pipe=rt.pipeline;dev=rt.runtime_device
    assets=pipe.visual_tower.frontend.reference_assets
    with torch.no_grad():
        text=assets.encode_text(("",),device=dev,dtype=torch.bfloat16).detach().clone()
        assert tuple(text.shape)==(1,512,4096),str(text.shape)
        samples=[]
        for q,a,v in clips:
            cb=pipe.canonicalize({n:torch.from_numpy(v[k]) for n,k in zip(rt.config.data.camera_names,VIEWS,strict=True)})
            z=assets.encode_video(cb.video.to(dev),placements=cb.placements,reset_cache=True).detach().clone()
            samples.append((z,torch.from_numpy(q[0]).to(dev),db.uv(task,q[:,:3])))
        assert torch.equal(samples[0][0][:,:,:1],samples[1][0][:,:,:1])
    torch.manual_seed(733);lora=adapters(pipe)
    torch.manual_seed(731);module=(TrajectoryInjector() if arm=='A' else TokenInjector()).to(dev)
    assert sum(p.numel() for p in module.parameters())==2768
    assert {id(p) for p in pipe.parameters() if p.requires_grad}=={id(p) for p in lora.parameters()}
    assert not any(p.requires_grad for p in comp.runtime.pipeline.parameters())
    opt=torch.optim.AdamW([dict(params=module.parameters(),lr=1e-4),dict(params=lora.parameters(),lr=3e-5)],weight_decay=.01)
    params=list(module.parameters())+list(lora.parameters())
    loss_seeds=tuple(range(73000,73008))
    def measure():
        with torch.no_grad():
            return [paired_loss(rt,module,arm,samples,text,s,False) for s in loss_seeds]
    pre=measure();before=generated(rt,comp,module,arm,clips,samples,target,'before',pair['context'])
    losses=[]
    for step in range(1,151):
        opt.zero_grad(set_to_none=True)
        values=paired_loss(rt,module,arm,samples,text,17000+step,True)
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if step==1:assert module.output.weight.grad is not None and module.output.weight.grad.abs().max()>0
        opt.step();losses.append([step,*values,float(grad)])
    post=measure();after=generated(rt,comp,module,arm,clips,samples,target,'after',pair['context'])
    res=dict(arm=arm,pair=pair,flow_before=float(np.mean(pre)),flow_after=float(np.mean(post)),eval_seeds=loss_seeds,
        flow_by_seed_before=pre,flow_by_seed_after=post,before=before,after=after,train=losses,
        verified_shared_sigma_eps_pairs=len(losses)+2*len(loss_seeds),parameters=2768,seconds=time.monotonic()-start)
    if arm=='A':res['new_A150_val_norms']=val_norms(rt,module,db)
    with (target/'adapter150.pt').open('xb') as f:
        torch.save(dict(arm=arm,injector=module.state_dict(),video_qv=lora.state_dict(),step=150),f)
    write_json('result.json',res,target);db.close()
    print('DONE',arm,res['flow_after'],after['response'],flush=True)
