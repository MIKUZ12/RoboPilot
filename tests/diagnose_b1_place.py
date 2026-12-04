"""Replay locked Val controls, swap the future video at handover, and compare paired action plans."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn.utils import parametrize

from idm_book_data import ROOT, Demo, VIEWS, write_json
from idm_book_sim import ContactTrace, make_env, start_demo, state8, cameras
from open_wam.evals import libero_policy_planner
from open_wam.integrations.libero_rollout import extract_libero_rollout_observation
from open_wam.runtime.planning_contracts import PlannerRequest
from vta_val_reference import check_val
from vta_tracks_data import Tracks
from idm_book_policy import FrozenIDM
import run_vta_val_baseline as native
import vta_sibling_probe as sibling
import vta_cf_ablation as experiment
import vta_robot_pretrain_ablation as base

SOURCE = ROOT / 'experiments/vta-robot-pretrained-hNaUbBe6'
CLOSED = SOURCE / 'multi/B1/closed/empty'
SITE = 'desk_caddy_1_back_contain_region'
CHUNK = 16


def read(path):
    return json.loads(path.read_text())


def initialize(env, demo):
    start_demo(env, demo)
    env.step(demo.actions[0])
    return env.set_init_state(demo.states[1])


class Trace(ContactTrace):
    def __init__(self, env, obs):
        super().__init__(env)
        self.site_id = env.sim.model.site_name2id(SITE)
        self.initial = self.geometry(obs)
        self.control = []
        self.samples = []
        self.physics_step = env.sim.step

    def geometry(self, obs):
        q = state8(obs)
        target = self.data.site_xpos[self.site_id]
        rotation = self.data.site_xmat[self.site_id].reshape(3, 3)
        half_size = self.model.site_size[self.site_id]
        book = self.data.xpos[self.book_id]
        book_delta = book - target
        eef_delta = q[:3] - target
        box_half = np.abs(rotation @ half_size)
        return dict(eef=q[:3].tolist(), rotvec=q[3:6].tolist(), book=book.tolist(), caddy_target=target.tolist(),
                    target_half_size=box_half.tolist(), book_delta=book_delta.tolist(), eef_delta=eef_delta.tolist(),
                    eef_minus_book=(q[:3]-book).tolist(), qpos=q[-2:].tolist(),
                    book_in_xy=bool((np.abs(book_delta[:2]) < box_half[:2]).all()),
                    eef_in_xy=bool((np.abs(eef_delta[:2]) < box_half[:2]).all()),
                    width_m=float(abs(q[-2]-q[-1])), lift_m=float(book[2]-self.start_z),
                    book_quat=self.data.xquat[self.book_id].tolist())

    def observe_tick(self, *args, **kwargs):
        result = self.physics_step(*args, **kwargs)
        row = self.measure_contacts()
        row['book_at_tick'] = self.data.xpos[self.book_id].tolist()
        self.samples.append(row)
        return result

    def execute(self, action):
        self.samples.clear()
        with patch.object(self.env.sim, 'step', self.observe_tick):
            obs, reward, done, _ = self.env.step(np.clip(action, -1, 1))
        assert len(self.samples) == 25
        success = bool(self.env.check_success())
        self.record(state8(obs), reward, success)
        peak = max(self.samples, key=lambda r: r['peak_obstacle_n'])
        impact = next((i for i, r in enumerate(self.samples, 1) if r['peak_obstacle_n'] >= 5), None)
        self.control.append(dict(**self.geometry(obs), t=len(self.rows), action=np.asarray(action).tolist(),
            table=self.samples[-1]['table_contact'], fingertips=self.samples[-1]['finger_contacts'],
            bilateral=any(len(r['finger_contacts']) == 2 for r in self.samples),
            lifted_bilateral=any(len(r['finger_contacts']) == 2 and r['lift_m'] >= .02 and not r['table_contact'] for r in self.samples),
            impact_tick=impact, peak_n=peak['peak_obstacle_n'], peak_pair=peak['peak_pair'], success=success))
        return obs, done or success


def stable_lift(rows, height):
    for end in range(2, len(rows)):
        span = rows[end-2:end+1]
        if all(r['lift_m'] >= height and not r['table'] for r in span) and any(r['lifted_bilateral'] for r in span):
            return span[0]['t'], span[-1]['t']
    return None


def held(r):
    return r['lift_m'] >= .02 and not r['table'] and bool(r['fingertips'])


def closest(rows, key):
    if not rows:
        return None
    dx = lambda r: r[key+'_delta']
    xy = min(rows, key=lambda r: np.linalg.norm(dx(r)[:2]))
    z = min(rows, key=lambda r: abs(dx(r)[2]))
    return dict(xy_cm=100*float(np.linalg.norm(dx(xy)[:2])),xy_t=xy['t'],
                z_cm=100*abs(dx(z)[2]),signed_z_cm=100*dx(z)[2],z_t=z['t'])


def summarize(trace, length):
    rows = trace.control
    lift = stable_lift(rows, .02)
    peak = max(rows, key=lambda r: r['lift_m'])
    impacts = [r for r in rows if r['impact_tick'] is not None]
    near = [r for r in rows if r['book_in_xy'] and held(r)]
    carrying = [r for r in rows if held(r)]
    # Also show near-goal behavior before the earliest clearly lost grasp.
    begin = (stable_lift(rows,.05) or lift or (1,1))[1]
    loss = next((rows[i] for i in range(begin,len(rows)-2) if not any(held(r) for r in rows[i:i+3])), None)
    first_carry = [r for r in carrying if loss is None or r['t'] < loss['t']]
    contact_loss_at = None if loss is None else loss['t']
    clock = [rows[t-1] for t in sorted({length-1, min(length, len(rows)), 224, 240, 256}) if 0<t<=len(rows)]
    return dict(stable_lift=lift,first_lift_bilateral=next((r['t'] for r in rows if r['lifted_bilateral']), None),
        stable_5cm=stable_lift(rows,.05),peak_height_cm=100*peak['lift_m'],peak_t=peak['t'],
        min_book=closest(rows,'book'),min_eef=closest(rows,'eef'),carried_min_book=closest(carrying,'book'),
        carried_min_eef=closest(carrying,'eef'),first_carry_min_book=closest(first_carry,'book'),
        initial=trace.initial,first_collision=impacts[0] if impacts else None,
        collision_controls=len(impacts),placement=any(r['success'] for r in rows),steps=len(rows),
        lost_first_lift_t=contact_loss_at,loss_row=loss,
        carried_in_goal_xy=len(near),first_carried_in_goal_xy=near[0] if near else None,
        open_in_goal_xy=sum(r['action'][-1]<0 for r in near),
        goal_xy_width_mm=[1000*min(r['width_m'] for r in near),1000*max(r['width_m'] for r in near)] if near else None,
        first_open_after_grasp=next((r for r in rows[begin:] if r['action'][-1]<0),None),
        max_width_mm_after_5cm=1000*max((r['width_m'] for r in rows[begin+2:]),default=0),
        clock=clock)


def compare(live, ref):
    return dict(eef_error_cm=100*np.linalg.norm(np.subtract(live['eef'], ref['eef'])),
        eef_offset_cm=(100*np.subtract(live['eef'],ref['eef'])).tolist(),
        book_error_cm=100*np.linalg.norm(np.subtract(live['book'],ref['book'])),
        book_offset_cm=(100*np.subtract(live['book'],ref['book'])).tolist(),
        grip_relative_error_cm=100*np.linalg.norm(np.subtract(live['eef_minus_book'],ref['eef_minus_book'])),
        orientation_deg=float(np.degrees((rotation(live['rotvec']).inv()*rotation(ref['rotvec'])).magnitude())),
        width_diff_mm=1000*(live['width_m']-ref['width_m']),
        book_tilt_difference_deg=float(np.degrees((quat(live['book_quat']).inv()*quat(ref['book_quat'])).magnitude())))


def rotation(angles):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(angles)


def quat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.roll(q,-1))


def audit(demo, folder):
    saved = read(CLOSED / f'sim_{demo.number}_empty.json')
    contact = read(CLOSED / f'contact_{demo.number}_empty.json')
    env = make_env()
    try:
        for kind in ('expert','original'):
            obs = initialize(env,demo)
            tracer = Trace(env,obs)
            if kind == 'original':
                errors = []
                for chunk in saved['chunks']:
                    errors.append(float(np.max(np.abs(state8(obs)-chunk['observed_state']))))
                    for a in chunk['actions']:
                        obs,_ = tracer.execute(a)
                for r,orig,c in zip(tracer.control,saved['physical_trace'],contact['per_control'],strict=True):
                    assert r['bilateral']==c['bilateral'] and r['lifted_bilateral']==c['lifted_bilateral']
                    assert abs(r['width_m']-orig['width_m'])<1e-5 and abs(r['lift_m']-orig['lift_m'])<1e-5
                assert max(errors)<1e-5, max(errors)
            else:
                for a in demo.actions[1:]:
                    obs,_ = tracer.execute(a)
            summary = summarize(tracer,demo.length)
            summary['handover'] = CHUNK * ((summary['stable_5cm'][1]+CHUNK-1)//CHUNK)
            if kind == 'original':
                summary['max_replay_state8_error']=max(errors)
            write_json(f'{kind}.json',dict(summary=summary,rows=tracer.control),folder)
    finally:
        env.close()


def encode_counterfactual(rt, obs, demo, j):
    pipe=rt.pipeline
    views={n:torch.from_numpy(np.ascontiguousarray(np.concatenate([cameras(obs)[key][None], demo.future_views(j)[key]],axis=0)[:,::-1]))
           for n,key in zip(rt.config.data.camera_names,VIEWS,strict=True)}
    packed=pipe.canonicalize(views)
    tower=pipe.visual_tower
    snapshot=tower.frontend.snapshot_runtime_state()
    try:
        return tower.frontend.reference_assets.encode_video(packed.video.to(rt.runtime_device),placements=packed.placements,reset_cache=True).detach()
    finally:
        tower.frontend.restore_runtime_state(snapshot)


def conditioned_plan(job, planner, request, obs, uv, demo, route):
    rec={}
    original=libero_policy_planner.infer_video_conditioned_action
    def supply(composition, **kw):
        z=encode_counterfactual(job.comp.runtime,obs,demo,request.end)
        assert z.shape==(1,48,5,8,16)
        old=kw['generated_video']
        kw['generated_video']=replace(old,latents=z[:,:,1:].to(old.latents))
        return original(composition, **kw)
    with native.instrument(job.rt,job.comp,rec),parametrize.cached(),sibling.intervention(job.rt,job.mod,uv,'B') as stat:
        if route=='gt':
            with patch.object(libero_policy_planner,'infer_video_conditioned_action',supply):
                result=planner.plan(request)
        else:
            result=planner.plan(request)
    assert stat['calls']==20
    return result,rec


@torch.inference_mode()
def panel(job,demo,obs,rec,uv,j,label,folder):
    consumer=FrozenIDM.__new__(FrozenIDM)
    consumer.rt=job.comp.runtime;consumer.device=consumer.rt.runtime_device
    consumer.config=consumer.rt.config;consumer.plan=job.comp.consumer_plan
    vf=job.rt.pipeline.visual_tower.frontend
    state=vf.snapshot_runtime_state()
    try:
        gen=native.decoded(job.rt,rec)
    finally:
        vf.restore_runtime_state(state)
    cf=encode_counterfactual(consumer.rt,obs,demo,j)
    predicted=torch.cat([cf[:,:,:1],rec['pred'].to(cf)],dim=2)
    actual={
        'real_future':consumer.infer(cf,state8(obs),'A',j//16),
        'generated_future':consumer.infer(predicted,state8(obs),'A',j//16)}
    ref=np.concatenate([np.ascontiguousarray(demo.images[v][np.minimum(j+np.arange(17),demo.length-1),::-1]) for v in VIEWS],axis=2)
    from eval_vta_tracks import track
    ext_tracks={name:track(clip[:,:,:128],uv[0]) for name,clip in [('real',ref),('generated',gen)]}
    from visualize_vta_track_pairs import flow
    movie_agreement={}
    for i,view in enumerate(('external','wrist')):
        l=slice(128*i,128*(i+1))
        gf,rf=flow(gen[:,:,l],16),flow(ref[:,:,l],16)
        mask=np.linalg.norm(rf,axis=-1)>1.
        movie_agreement[view]=dict(motion_pixels=int(mask.sum()),
            projection=float(np.sum(gf[mask]*rf[mask])/max(np.sum(rf[mask]**2),1e-8)),
            mean_gt_px=float(np.linalg.norm(rf[mask],axis=-1).mean()) if mask.any() else 0.,
            mean_generated_px=float(np.linalg.norm(gf[mask],axis=-1).mean()) if mask.any() else 0.)
    canvas=Image.new('RGB',(256*5,2*148));draw=ImageDraw.Draw(canvas)
    for row,(name,video) in enumerate([('expert RGB',ref),('B1 RGB',gen)]):
        for col,i in enumerate((0,4,8,12,16)):
            canvas.paste(Image.fromarray(video[i]),(256*col,148*row+20))
            draw.text((256*col+3,148*row+3),f'{name} +{i}   external | wrist')
    canvas.save(folder/f'{label}_t{j:03d}.jpg',quality=94)
    np.savez_compressed(folder/f'{label}_t{j:03d}.npz',generated=gen,real=ref,uv=uv,**actual)
    info={k:dict(steps=v[:,[0,1,2,6]].tolist(),sum_xyz=v[:,:3].sum(0).tolist(),open_steps=np.flatnonzero(v[:,-1]<0).tolist()) for k,v in actual.items()}
    write_json(f'{label}_t{j:03d}.json',dict(t=j,info=info,flow=movie_agreement,external_tracking=ext_tracks,uv=uv.tolist()),folder)
    print('PANEL',demo.number,label,j,{k:(v['sum_xyz'],v['open_steps']) for k,v in info.items()},flush=True)


@torch.inference_mode()
def rollout(job,demo,folder,route):
    history=read(folder/('expert.json' if route=='gen' else 'gen.json' if route=='tail' else 'original.json'))
    expert=read(folder/'expert.json')
    j0=history.get('handover', history['summary'].get('handover'))
    assert j0%16==0 and j0+16<demo.length
    env=make_env()
    try:
        obs=initialize(env,demo); trace=Trace(env,obs)
        scene=extract_libero_rollout_observation(obs)
        planner,request=native.first_request(job.rt,job.comp,demo.number,'empty',scene)
        tracks=job.db.uv(9,demo.proprio[:,:3]); records=[]; detected=False
        max_t=demo.length-1+160
        panel_dir=folder/'panels';panel_dir.mkdir(exist_ok=True)
        original_before=read(folder/'original.json')
        os=original_before['summary']
        # Use the last full block before first contact, or the block of closest held approach.
        if os['first_collision']:
            impact=os['first_collision']['t']
            replay_panel_at=max(0,((impact-1)//16-1)*16)
        else:
            replay_panel_at=(((os['first_carry_min_book'] or os['carried_min_book'])['xy_t']-1)//16)*16
        if route=='tail':
            # Use the first boundary whose current observation is in the rear-slot XY footprint.
            near=next((r['t'] for r in history['rows'] if r['t']%16==0 and r['book_in_xy']),None)
            replay_panel_at=near if near is not None else ((history['summary']['min_book']['xy_t']-1)//16)*16
        if route in ('audit','tail'):
            max_t=replay_panel_at+1
        for j in range(0,max_t,CHUNK):
            idx=np.minimum(j+np.arange(17),len(tracks)-1);uv=tracks[idx]
            active='gt' if route=='gt' and j>=j0 else 'gen'
            pred,rec=conditioned_plan(job,planner,request,obs,uv,demo,active)
            start=trace.initial if j==0 else trace.control[-1]
            if route in ('audit','tail') and j==replay_panel_at:
                panel(job,demo,obs,rec,uv,j,'original' if route=='audit' else 'near_slot',panel_dir)
                break
            lookahead=(route=='gen' and j>=j0 and not detected and j<demo.length-1)
            # Save just the first few frames needed if this block crosses the 5 cm drift criterion.
            start_obs=obs
            pred_actions=np.stack([s.raw_action for s in pred.steps])
            real_history=[scene]; commands=[]
            for k,raw in enumerate(pred_actions[:min(16,max_t-j)]):
                if route in ('audit','tail') or j<j0:
                    a=history['rows'][j+k]['action']
                else:
                    a=raw
                obs,terminal=trace.execute(a)
                scene=extract_libero_rollout_observation(obs)
                commands.append(np.clip(a,-1,1));real_history.append(scene)
                planner.artifacts.executed(a,scene,timestep=j+len(commands),terminal=terminal,success=env.check_success())
                if terminal:break
            if j<j0 or route in ('audit','tail'):
                end=history['rows'][j+len(commands)-1]
                assert np.max(np.abs(np.subtract(trace.control[-1]['eef'],end['eef'])))<1e-5
            if lookahead:
                end_t=j+len(commands)
                end=trace.control[-1]
                ref=expert['rows'][min(end_t,len(expert['rows']))-1]
                if compare(end,ref)['eef_error_cm']>=5 or end['impact_tick'] is not None:
                    detected=True
                    panel(job,demo,start_obs,rec,uv,j,'expert_to_B1_first_drift',panel_dir)
            records.append(dict(t=j,route='replay' if (j<j0 or route in ('audit','tail')) else active,
                planned=pred_actions.tolist(),executed=np.asarray(commands).tolist()))
            if terminal:break
            request=PlannerRequest(pred.session,tuple(real_history),tuple(commands),j,j+len(commands),True,'val',j//16+1)
        if route not in ('audit','tail'):
            live=trace.control[j0-1];reference=expert['rows'][j0-1]
            diffs=compare(live,reference)
            jt=expert['summary']['handover']
            paired=compare(live,expert['rows'][jt-1])
            write_json(f'{route}.json',dict(handover=j0,same_clock=diffs,expert_matched_phase_t=jt,phase_matched=paired,
                summary=summarize(trace,demo.length),rows=trace.control,plans=records),folder)
    finally:
        env.close()


def main(number,folder,mode):
    check_val(number)
    demo=Demo(number)
    target=folder/f'demo{number}';target.mkdir(parents=True,exist_ok=True)
    if not (target/'original.json').exists() or not (target/'expert.json').exists():
        audit(demo,target)
    if mode=='audit':
        return
    # Load with the strict robot-pretrained remapping and the exact frozen A composition used at training evaluation.
    def run(job):
        payload=torch.load(SOURCE/'multi/B1/checkpoint_2000.pt',weights_only=True,map_location=job.dev)
        assert payload['step']==2000
        job.mod.load_state_dict(payload['injector']);job.lora.load_state_dict(payload['video_qv'])
        job.mod.requires_grad_(False);job.lora.requires_grad_(False)
        del payload
        for branch in (('tail',) if mode=='tail' else ('gen','gt','audit')):
            if not (target/f'{branch}.json').exists():
                rollout(job,demo,target,branch)
        job.db.close()
    with patch.object(experiment.Experiment,'run',run):
        base.run(folder/f'runtime_{number}_{mode}','single','B1')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('number',type=int,choices=(14,22,43))
    parser.add_argument('folder',type=Path)
    parser.add_argument('--mode',choices=('all','audit','tail'),default='all')
    args=parser.parse_args()
    main(args.number,args.folder,args.mode)
