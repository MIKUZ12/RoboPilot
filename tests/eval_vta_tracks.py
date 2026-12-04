"""Blinded branch swaps and real 20 Hz LIBERO validation for the trajectory intervention."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import time
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
import torch
from torch.nn.utils import parametrize
from open_wam.evals.libero_policy_composition import ActionConsumerLoadOptions,load_video_action_composition
from open_wam.evals.libero_policy_runtime import load_libero_policy_runtime
from open_wam.models.policy_variants.dual_expert import inference as dual
from open_wam.models.common.denoising_cache import DenoisingCache
from open_wam.configs.enums import PolicyOutputModality
from open_wam.integrations.libero_rollout import LIBERO_ROLLOUT_VIEW_KEYS
import run_vta_val_baseline as native
from idm_book_data import Demo,write_json
from test_vta_trajectory_injector import TrajectoryInjector,inject
from train_vta_tracks import gaussian,adapters
from vta_tracks_data import Tracks,OUT,VIEWS,VAL_BOOK,cos
from prune_vta_tracks import prune


def load():
    opt=replace(native.producer_options(),set_overrides=("inference.guidance_scale=1.0",))
    rt=load_libero_policy_runtime(opt)
    comp=load_video_action_composition(primary_runtime=rt,primary_options=opt,consumer_options=ActionConsumerLoadOptions(
        config=native.IDM/"resolved_config.yaml",checkpoint=native.IDM/"model_state.pt",set_overrides=("backbone.load_text_conditioning=false",),
        runtime_device="cuda:1",action_device="cuda:1",frontend_device="cuda:1"))
    assert rt.config.inference.guidance_scale==1 and comp is not None
    for r in (rt,comp.runtime):r.pipeline.eval().requires_grad_(False)
    return rt,comp


@contextmanager
def trajectory(rt,mod,heat,scale):
    # Only the producer's video integration is guided. The two evaluations share
    # x_t, diffusion timestep, text, proprio and history, with independent KV caches.
    original=dual.denoise_video_action
    counts=[0,0]
    def denoise(prepared,**kw):
        if kw["requested"]!=frozenset({PolicyOutputModality.VIDEO}) or kw["supplied"]:
            return original(prepared,**kw)
        fn=kw['predict']
        neg_cache=DenoisingCache() if kw['inference'].use_cache else None
        def predict(st,cache):
            with inject(mod,heat,rt.pipeline.visual_tower):
                pos,action=fn(st,cache);counts[0]+=1
            if scale==1:return pos,action
            with inject(mod,torch.zeros_like(heat),rt.pipeline.visual_tower):
                neg,_=fn(st,neg_cache);counts[1]+=1
            return (neg.float()+scale*(pos.float()-neg.float())).to(pos),action
        return original(prepared,**{**kw,"predict":predict})
    # Effective LoRA weights remain constant across the 20 denoising calls.
    # The scope ends before a new checkpoint can be loaded.
    with parametrize.cached(),patch.object(dual,"denoise_video_action",denoise):
        yield
    assert counts==[20,0 if scale==1 else 20],counts


def observation(q,views):
    return {**{n:v[0].copy() for n,v in zip(LIBERO_ROLLOUT_VIEW_KEYS,[views[k] for k in VIEWS],strict=True)},
            "robot0_eef_pos":q[:3],"robot0_eef_quat":Rotation.from_rotvec(q[3:6]).as_quat().astype("float32"),
            "robot0_gripper_qpos":q[6:]}


def relative_response(delta,target):
    a=delta.reshape(-1).astype(np.float32);b=target.reshape(-1).astype(np.float32)
    return float(a@b/max(float(b@b),1e-10))


def track(video,uv0):
    # Common I0 only; both generated branches use the identical optical-flow initialization.
    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in video]
    mask=np.zeros(gray[0].shape,np.uint8);cv2.circle(mask,tuple(np.rint(uv0).astype(int)),12,255,-1)
    pts=cv2.goodFeaturesToTrack(gray[0],24,.02,3,mask=mask)
    if pts is None:return None
    start=pts.reshape(-1,2).copy()
    for a,b in zip(gray[:-1],gray[1:]):
        dest,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(15,15),maxLevel=2)
        back,inv,_=cv2.calcOpticalFlowPyrLK(b,a,dest,None,winSize=(15,15),maxLevel=2)
        keep=ok[:,0].astype(bool)&inv[:,0].astype(bool)&(np.linalg.norm((back-pts)[:,0],axis=1)<1.5)
        if keep.sum()<2:return None
        start=start[keep];pts=dest[keep]
    return np.median(pts[:,0]-start,axis=0).tolist()


def pixel_metrics(pred,gt,uv,wrist):
    arr=np.stack(pred).astype(np.float32);ref=np.stack(gt).astype(np.float32)
    d=arr[0,1:]-arr[1,1:];g=ref[0,1:]-ref[1,1:]
    y,x=np.mgrid[:128,:128]
    mask=np.ones(d.shape[:3],bool) if wrist else np.any(
        ((x-uv[:,1:,0,None,None])**2+(y-uv[:,1:,1,None,None])**2)<14**2,axis=0)
    out=dict(mae=float(np.abs(d[mask]).mean()),gt_mae=float(np.abs(g[mask]).mean()),
             agreement=relative_response(d[mask],g[mask]),quality_gt_mae=float(np.abs(arr[:,1:]-ref[:,1:]).mean()))
    if not wrist:
        moves=uv[:,-1]-uv[:,0]
        tracking=[[track(v,u) for v,u in zip(vids,uv[:,0],strict=True)] for vids in (pred,gt)]
        out.update(tracked_generated_px=tracking[0],tracked_ground_truth_px=tracking[1],true_2d_delta_px=moves.tolist())
        if all(v is not None for v in tracking[0]):
            out['tracked_cos']=[cos(np.array(p),m) for p,m in zip(tracking[0],moves,strict=True)]
        if all(v is not None for v in tracking[1]):
            out['tracker_gt_error_px']=np.linalg.norm(np.array(tracking[1])-moves,axis=1).tolist()
    return out


def montage(folder,context,gt,generated):
    im=Image.new("RGB",(5*256,4*146))
    draw=ImageDraw.Draw(im)
    for row,(label,video) in enumerate(zip(("GT a","GT b","pred a","pred b"),[*gt,*generated],strict=True)):
        for col,t in enumerate((0,4,8,12,16)):
            pos=(256*col,146*row)
            draw.text(pos,f"{label}   t={t}    external | wrist")
            im.paste(Image.fromarray(video[t]),(pos[0],pos[1]+16))
    im.save(folder/f"pair_{context}.jpg",quality=92)


def evaluate(rt,comp,mod,db,panel,stage,step,scale):
    folder=OUT/f"stage{stage}"/f"val_{step}_{scale:g}"
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"metrics.json").exists():return json.loads((folder/"metrics.json").read_text())
    results=[]
    for item in panel['pairs']:
        task,ctx=item['task'],item['context']
        clips=[db.clip('cf',task,e,0) for e in item['ids']]
        obs=observation(clips[0][0][0],clips[0][2])
        generated=[];gt=[];actions=[];uv=[];timing=[]
        for q,a,views in clips:
            uv.append(db.uv(task,q[:,:3]));heat=gaussian(uv[-1][1:],rt.runtime_device)
            with trajectory(rt,mod,heat,scale):
                rec=native.block(rt,comp,task,"empty",obs)
            generated.append(native.decoded(rt,rec))
            gt.append(np.concatenate([views[k] for k in VIEWS],axis=2))
            actions.append(rec["actions"]);timing.append([rec['VTA'],rec['A'],rec['total']])
        uv=np.stack(uv); pred=np.stack(actions)[:,:,:3].sum(1)
        true=np.stack([c[1][:,:3].sum(0) for c in clips])
        actual=pred[0]-pred[1];target=true[0]-true[1]
        aligned=[cos(p,t) for p,t in zip(pred,true,strict=True)]
        crossed=[cos(p,t) for p,t in zip(pred,true[::-1],strict=True)]
        cr=cos(actual,target);response=relative_response(actual,target)
        follows=bool(cr>=.5 and response>=.25 and np.all(np.array(aligned)>crossed))
        gen=np.stack(generated);truth=np.stack(gt)
        ext=pixel_metrics(gen[:,:,:,:128],truth[:,:,:,:128],uv,False)
        wrist=pixel_metrics(gen[:,:,:,128:],truth[:,:,:,128:],uv,True)
        row=dict(context=ctx,task=task,ids=item['ids'],own_cos=aligned,cross_cos=crossed,
                 pred_pair_cos=cos(*pred),gt_pair_cos=cos(*true),delta_cos=cr,displacement_ratio=response,follow=follows,
                 external=ext,wrist=wrist,seconds=timing)
        results.append(row)
        montage(folder,ctx,gt,generated)
        np.savez_compressed(folder/f'pair_{ctx}.npz',generated=gen,gt=truth,uv=uv,actions=actions,gt_actions=[c[1] for c in clips])
    n=len(results)
    count=lambda key:sum(r[key]['mae']>=.5 and r[key]['agreement']>0 for r in results)
    summary=dict(stage=stage,step=step,scale=scale,n=n,following=sum(r["follow"] for r in results),
        repeatable=sum(r["delta_cos"]>=.5 and r["displacement_ratio"]>=.05 for r in results),
        external=count('external'),wrist=count('wrist'),median_ratio=float(np.median([r['displacement_ratio'] for r in results])),
        median_delta_cos=float(np.median([r['delta_cos'] for r in results])),
        times=np.median(np.array([r['seconds'] for r in results]).reshape(-1,3),axis=0).tolist(),rows=results)
    write_json("metrics.json",summary,folder)
    print("PROBE",stage,step,scale,{k:summary[k] for k in ('following','repeatable','external','wrist','median_ratio','median_delta_cos','times')},flush=True)
    return summary


def rollout(rt,comp,mod,db,stage,step,scale,ep):
    folder=OUT/f'stage{stage}'/f'closed_{step}_{scale:g}'
    folder.mkdir(parents=True,exist_ok=True);demo=Demo(ep)
    true_uv=db.uv(9,demo.proprio[:,:3])
    plan=native.ValPlanner.plan
    def conditioned(pl,req):
        uv=true_uv[np.minimum(req.end+np.arange(1,17),len(true_uv)-1)]
        with trajectory(rt,mod,gaussian(uv,rt.runtime_device),scale):
            return plan(pl,req)
    with patch.object(native,'OUT',folder),patch.object(native.ValPlanner,'plan',conditioned):
        native.live(rt,comp,ep,'empty')
    sim=json.loads((folder/f'empty/sim_{ep}_empty.json').read_text())
    contact=json.loads((folder/f'empty/contact_{ep}_empty.json').read_text())
    return dict(demo=ep,grasp=contact['grasped'],place=sim['summary']['task_success'],
        steps=sim['steps'],height_cm=100*sim['summary']['max_lift_m'],collision=contact['collision'])


def wait_file(path):
    while not path.is_file():time.sleep(5)


def rank(r):
    return (r['following'],min(r['external'],r['wrist']),max(-1,min(1,r['median_ratio'])))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',type=int,required=True,choices=(1,2))
    parser.add_argument('--matched-baseline',action='store_true')
    args=parser.parse_args();stage=args.stage
    panel=json.loads((OUT/'panel.json').read_text());db=Tracks();rt,comp=load()
    mod=TrajectoryInjector().to(rt.runtime_device).eval().requires_grad_(False)
    if args.matched_baseline:
        assert stage==1
        result=[rollout(rt,comp,mod,db,stage,0,1.,ep) for ep in VAL_BOOK]
        write_json('matched_baseline.json',result,OUT)
        db.close()
        return
    lora=adapters(rt.pipeline).eval().requires_grad_(False) if stage==2 else torch.nn.ModuleList()
    folder=OUT/f'stage{stage}';folder.mkdir(exist_ok=True)
    def load_step(step):
        if step:
            file=folder/f'step{step}.pt';wait_file(file)
            ck=torch.load(file,map_location='cpu',weights_only=True)
            mod.load_state_dict(ck['injector']);lora.load_state_dict(ck['lora'])
    if stage==1:
        zero=evaluate(rt,comp,mod,db,panel,stage,0,1.)
        assert all(r['external']['mae']==0 and r['wrist']['mae']==0 for r in zero['rows'])
    checkpoints=[]
    for step in range(100,(600 if stage==1 else 800)+1,100):
        load_step(step)
        checkpoints.append(evaluate(rt,comp,mod,db,panel,stage,step,1.))
        prune(folder)
    best=max(checkpoints,key=rank);step=best['step'];load_step(step)
    scales=[best]
    if any(2*r['repeatable']>=r['n'] for r in checkpoints):
        scales.extend(evaluate(rt,comp,mod,db,panel,stage,step,s) for s in (1.5,2.,3.))
    # 3x is a diagnostic stress test. Only scales up to 2 can pass the gate.
    choice=max((r for r in scales if r['scale']<=2),key=rank)
    scale=choice['scale']
    live=[rollout(rt,comp,mod,db,stage,step,scale,ep) for ep in VAL_BOOK]
    passed=(min(choice['following'],choice['external'],choice['wrist'])>=.75*choice['n']
            and all(r['grasp'] and r['place'] for r in live))
    decision=dict(stage=stage,step=step,scale=scale,passed=passed,closed=live,
        next="stop" if passed or stage==2 else "stage2")
    write_json('decision.json',decision,folder)
    prune(folder)
    print('DECISION',decision,flush=True)
    db.close()


if __name__=='__main__':
    main()
