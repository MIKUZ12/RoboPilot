"""Run locked Val CFG sweeps and matched live placements for mixed B1 checkpoints."""
import argparse
from collections import Counter
import csv
import itertools
from pathlib import Path
import time

import numpy as np
import torch

from diagnose_b1_place import Trace, initialize, panel, read, summarize
from idm_book_data import Demo, ROOT, write_json
from idm_book_sim import make_env, state8
from open_wam.integrations.libero_rollout import extract_libero_rollout_observation
from open_wam.runtime.planning_contracts import PlannerRequest
import run_vta_val_baseline as native
from run_b1_mixed import Mixed, SEEDS, SCALES, evaluate, frozen_consumer, guidance
from vta_cf_ablation_data import save
from vta_val_reference import check_val


def checkpoints(root):
    config=read(root/'train_done.json')
    return sorted({config['best'],config['final']})


def load_for_eval(root,key,step):
    job=Mixed(root,'cuda:0',root/'loader'/f'eval_{key}')
    job.load(step)
    job.comp=frozen_consumer(job.rt,job.options,'cuda:0')
    job.mod.requires_grad_(False)
    job.lora.requires_grad_(False)
    return job


def sweep(root,scale):
    steps=checkpoints(root)
    job=load_for_eval(root,f'cfg{scale:g}',steps[0])
    for step in steps:
        job.load(step)
        for seed in SEEDS:
            record=evaluate(job,step,seed,scale)
            print('Val',step,scale,seed,record['following'],record['median_response'],flush=True)
    job.db.close()


def choose(root):
    choices={}
    for step in checkpoints(root):
        per_cfg=[]
        for scale in SCALES:
            rows=[read(root/'val'/f'{step:04d}'/f'cfg{scale:g}'/f'seed{k}'/'metrics.json') for k in SEEDS]
            follow=[r['following'] for r in rows]
            shared=len(set.intersection(*[{r['context'] for r in row['rows'] if r['follow']} for row in rows]))
            median=float(np.median([r['median_response'] for r in rows]))
            per_cfg.append(dict(scale=scale,following=follow,intersection=shared,median_response=median))
        best=max(per_cfg,key=lambda r:(min(r['following']),r['intersection'],sum(r['following']),r['median_response'],-r['scale']))
        choices[str(step)]=dict(best=best['scale'],runs=sorted({1.,best['scale']}),per_cfg=per_cfg)
    save(root/'cfg_selection.json',choices)
    return choices


@torch.inference_mode()
def closed(job,step,scale,ep,*,max_steps=None,grasp_panels=False,phase_window=None):
    check_val(ep)
    folder=job.root/'closed'/f'{step:04d}'/f'cfg{scale:g}'/f'demo{ep}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists():
        return read(folder/'metrics.json')
    demo=Demo(ep)
    env=make_env()
    try:
        obs=initialize(env,demo)
        trace=Trace(env,obs)
        scene=extract_libero_rollout_observation(obs)
        planner,request=native.first_request(job.rt,job.comp,ep,'empty',scene)
        block_rollouts=[]
        deadline=demo.length-1+160
        if max_steps is not None:
            deadline=min(deadline,max_steps)
        uv=job.db.uv(9,demo.proprio[:,:3])
        phase=0
        phase_log=[]
        start=time.monotonic()
        for j in range(0,deadline,16):
            if phase_window is None:
                anchor=min(j,len(uv)-1)
            else:
                anchor_stop=min(phase+phase_window,len(uv)-1)+1
                residual=demo.proprio[phase:anchor_stop,:3]-state8(obs)[:3]
                phase+=int(np.argmin(np.einsum('ij,ij->i',residual,residual)))
                anchor=phase
            indices=np.minimum(anchor+np.arange(17),len(uv)-1)
            path=uv[indices]
            phase_log.append(dict(control=j,expert_anchor=anchor,expert_end=int(indices[-1])))
            rec={}
            with native.instrument(job.rt,job.comp,rec),guidance(job.rt,job.mod,path,scale):
                prediction=planner.plan(request)
            frames=[scene]
            controls=[]
            current=obs
            for step_action in prediction.steps[:min(16,deadline-j)]:
                a=np.clip(step_action.raw_action,-1,1)
                obs,terminal=trace.execute(a)
                scene=extract_libero_rollout_observation(obs)
                frames.append(scene);controls.append(a)
                planner.artifacts.executed(a,scene,timestep=j+len(controls),terminal=terminal,success=env.check_success())
                if terminal:
                    break
            block_rollouts.append((j,path,current,{k:rec[k].cpu() for k in ('pred','i0')},[rec['VTA'],rec['A']]))
            if terminal:
                break
            request=PlannerRequest(prediction.session,tuple(frames),tuple(controls),j,j+len(controls),True,'val',len(block_rollouts))
        result=summarize(trace,demo.length)
        most_near=result['carried_min_book'] or result['min_book']
        xy_anchor=((most_near['xy_t']-1)//16)*16
        release=result['first_open_after_grasp']
        selected={'carry_or_approach':xy_anchor}
        if release and abs(release['t']-xy_anchor)>16:
            selected['release_or_open']=((release['t']-1)//16)*16
        if result['first_collision']:
            selected['collision']=((result['first_collision']['t']-1)//16)*16
        if grasp_panels:
            first_close=next((r for r in trace.control if r['action'][-1]>0),None)
            if first_close:
                selected['first_close']=((first_close['t']-1)//16)*16
            if len(trace.control)>32:
                selected['grasp_anchor']=32
        assets=[]
        for j,path,current,rec,_ in block_rollouts:
            labels=[k for k,v in selected.items() if v==j]
            if labels:
                label='_'.join(labels)
                gpu_rec={k:v.to(job.dev) for k,v in rec.items()}
                panel(job,demo,current,gpu_rec,path,j,label,folder)
                assets.append(str(folder/f'{label}_t{j:03d}.jpg'))
        max_force=max(r['peak_n'] for r in trace.control)
        row=dict(demo=ep,checkpoint=step,scale=scale,grasp=bool(result['stable_lift']),place=result['placement'],
            collision=bool(result['first_collision']),peak_force_n=max_force,steps=result['steps'],
            peak_height_cm=result['peak_height_cm'],book_min_xy_cm=result['min_book']['xy_cm'],
            book_held_min_xy_cm=most_near['xy_cm'] if result['carried_min_book'] else None,
            shortest_xyz_book_at_held=result['carried_min_book'],first_collision=result['first_collision'],
            summary=result,seconds=time.monotonic()-start,median_vta_a_seconds=np.median([p[-1] for p in block_rollouts],axis=0).tolist(),montages=assets)
        write_json('trajectory.json',dict(controls=trace.control,initial=trace.initial),folder)
        if phase_window is not None:
            write_json('phase.json',dict(window=phase_window,chunks=phase_log),folder)
        save(folder/'metrics.json',row)
        print('CLOSED',step,scale,ep,(row['grasp'],row['place'],row['collision'],row['steps']),flush=True)
        return row
    finally:
        env.close()


def rolls(root,ep):
    choices=read(root/'cfg_selection.json')
    steps=checkpoints(root)
    job=load_for_eval(root,f'closed{ep}',steps[0])
    for step in steps:
        job.load(step)
        for scale in choices[str(step)]['runs']:
            closed(job,step,scale,ep)
    job.db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('mode',choices=['sweep','choose','closed'])
    p.add_argument('--scale',type=float,choices=SCALES)
    p.add_argument('--demo',type=int,choices=(14,22,43))
    args=p.parse_args()
    if args.mode=='sweep':sweep(args.root,args.scale)
    elif args.mode=='choose':choose(args.root)
    else:rolls(args.root,args.demo)
