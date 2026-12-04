"""Evaluate only the fixed V0 step-2000 snapshot in physical LIBERO rollouts."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn.utils import parametrize

from diagnose_b1_place import initialize
from eval_vta_tracks import track
from idm_book_data import ROOT, VIEWS, write_json
from idm_book_sim import state8
from libero10_val_cases import make_env
from libero10_val_trace import ValContact
from open_wam.configs.enums import PolicyOutputModality
from open_wam.integrations.libero_rollout import LIBERO_ROLLOUT_VIEW_KEYS, extract_libero_rollout_observation
from open_wam.models.policy_variants.dual_expert import inference as dual
from open_wam.runtime.planning_contracts import PlannerRequest
from pilot_wan_robomaster_rebuild import control_state, physics, set_control_state, set_physics
from probe_wan_robomaster_replay import camera, project
import run_vta_val_baseline as native
from train_wan_robomaster_v0_fm import Model, SEED
from visualize_vta_track_pairs import wrist_response
from wan_robomaster_geometry import Geometry
from wan_robomaster_spatial import Motion, inject_spatial
from wan_robomaster_v0_data import mirror, read, sha, split


def lockfile(out):
    p=out/'Val-v0-frozen/manifest.json'
    assert p.is_file()
    assert sha(p)==read(p.with_name('seal.json'))['sha256']
    m=read(p)
    assert m['version']=='Val-v0-frozen' and m['completed'] and m['seed']==173
    assert m['checkpoint_step']==2000 and m['cfg']==1.0 and m['text']==['']
    cases=m['cases']
    assert len(cases)==12 and len({(c['kind'],c['task'],c['demo']) for c in cases})==12
    assert sum(c['kind']=='path' for c in cases)==6
    legal={tuple(p) for p in split('val')['experts']}
    for c in cases:
        assert (c['task'],c['demo']) in legal and len(c['routes'])==2 and c['horizon']>16
        assert mirror(c['hdf5']).resolve(strict=True).is_relative_to(ROOT/'dataset/libero_10')
        for route in c['routes']:
            path=mirror(route['path']).resolve(strict=True)
            assert path.is_relative_to(out/'Val-v0-frozen') and sha(path)==route['sha256']
        if c['kind']=='order':assert c['expected_order'][0]==c['expected_order'][1][::-1]
        else:assert c['requested_max_3d_cm']>=10 and c['requested_max_2d_px']>=4
    return cases


def seal(out):
    old=read(out/'val_lock.json')
    assert old['completed'] and len(old['cases'])==12
    dst=out/'Val-v0-frozen'
    dst.mkdir(exist_ok=False)
    def publish(case):
        routes=[]
        for i,entry in enumerate(case['routes']):
            provision=mirror(entry['path'])
            assert provision.is_relative_to(out/'conditions')
            file=dst/f"{case['kind']}_{case['task']}_{case['demo']}_{i}.npz"
            raw=provision.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==entry['sha256']
            with file.open('xb') as stream:stream.write(raw)
            file.chmod(0o444)
            routes.append(dict(**{k:v for k,v in entry.items() if k!='path'},path=str(file)))
        return dict(**{k:v for k,v in case.items() if k!='routes'},routes=routes)
    payload=dict(**{k:v for k,v in old.items() if k!='cases'},version='Val-v0-frozen',
        cases=[publish(c) for c in old['cases']],checkpoint_step=2000,cfg=1.,text=[''],consumer_text=None,
        metronome='absolute fixed control time, observer updated every 16 actions',turn_order_threshold_m=.025,
        checkpoint_independent=True,physical_plan_source_sha256=sha(out/'val_lock.json'),
        implementation_sha256=sha(Path(__file__)),lock_code_sha256=sha(Path(__file__).with_name('lock_wan_robomaster_v0_val.py')))
    write_json('manifest.json',payload,dst)
    write_json('seal.json',dict(sha256=sha(dst/'manifest.json')),dst)
    (dst/'manifest.json').chmod(0o444)
    lockfile(out)


def initial_reference(case):
    # Only reset states are read here. The condition is the sealed spatial
    # prescription, never a future observation from the reference episode.
    with h5py.File(mirror(case['hdf5']),'r') as f:
        g=f[f"data/demo_{case['demo']}"]
        return SimpleNamespace(xml=g.attrs['model_file'],states=g['states'][:2],actions=g['actions'][:1])


class ClosedStart:
    """One physical reset for both interventions of a Val pair."""

    def __init__(self,env,case):
        original=initialize(env,initial_reference(case))
        self.state=physics(env)
        self.controls=control_state(env)
        self.sites=env.sim.model.site_rgba.copy()
        self.buffers={k:deepcopy(v) for k,v in vars(env.robots[0]).items() if k.startswith('recent_')}
        self.images=packed(extract_libero_rollout_observation(original))
        self.q=state8(original)

    def restore(self,env):
        set_physics(env,self.state)
        set_control_state(env,self.controls)
        env.sim.model.site_rgba[:]=self.sites
        for k,v in self.buffers.items():
            setattr(env.robots[0],k,deepcopy(v))
        obs=env.env._get_observations(force_update=True)
        assert np.array_equal(self.state,physics(env))
        assert np.array_equal(self.images,packed(extract_libero_rollout_observation(obs)))
        assert np.array_equal(self.q,state8(obs))
        return obs


def safe_project(x,calibration):
    p,axes,f=calibration;c=(x-p)@axes
    safe=np.abs(c[...,2])>=1e-8
    result=np.zeros_like(c[...,:2])
    result[safe]=63.5+f*c[safe,:2]/c[safe,2,None]
    return result


def motion_at(model,geom,plan,t,calibration):
    raw=geom.read()[2]
    timeline=np.minimum(np.arange(t+1,t+17),len(plan['pad'])-1)
    phase=plan['phase'][timeline]
    indices=plan['target'][timeline]
    ids=np.unique(indices[phase]); assert len(ids)<=1
    target=int(ids[0]) if len(ids) else int(indices[0])
    if target<0:
        obj=np.zeros_like(raw[0]);assert not phase.any()
    else:
        obj=raw[geom.names.index(str(plan['names'][target]))+1]
    masks=np.unpackbits(np.stack([raw[0],obj]),axis=-1,count=128).astype(bool)
    place=project(plan['pad'][timeline],calibration)
    object_uv=project(plan['object'][timeline],calibration)
    def as_tensor(x,dtype):return torch.as_tensor(x,device=model.device,dtype=dtype)[None]
    return Motion(as_tensor(masks,torch.bool),as_tensor(place,torch.float32),
                  as_tensor(object_uv,torch.float32),as_tensor(phase,torch.bool)),place


def packed(observation):
    return np.concatenate([observation[key] for key in LIBERO_ROLLOUT_VIEW_KEYS],axis=1)


def first_latent(model,obs):
    frontend=model.pipe.visual_tower.frontend
    old=frontend.snapshot_runtime_state()
    try:
        p=model.pipe.canonicalize({n:torch.from_numpy(obs[k][None])
                                   for n,k in zip(model.rt.config.data.camera_names,LIBERO_ROLLOUT_VIEW_KEYS,strict=True)})
        z=model.assets.encode_video(p.video.to(model.device),placements=p.placements,reset_cache=True).detach().clone()
    finally:
        frontend.restore_runtime_state(old)
    assert z.shape==(1,48,1,8,16)
    return z[:,:,0,:,:8]


def generate(model,condition,frame,planner,request):
    rec={};noise=[]
    old=dual.denoise_video_action
    def denoise(prepared,**kwargs):
        if kwargs['requested']==frozenset({PolicyOutputModality.VIDEO}) and not kwargs['supplied']:
            predict=kwargs['predict']
            def note(state,cache):
                if not noise:
                    x=state.noisy_video[:,:,-4:].contiguous().view(torch.uint8).cpu().numpy()
                    noise.append(hashlib.sha256(x.tobytes()).hexdigest())
                return predict(state,cache)
            kwargs['predict']=note
        return old(prepared,**kwargs)
    with parametrize.cached(),inject_spatial(model.rt,model.mod,frame,condition,audit=False) as slots, \
         native.instrument(model.rt,model.comp,rec),patch.object(dual,'denoise_video_action',denoise):
        plan=planner.plan(request)
    assert slots['layer_calls']==300 and len(noise)==1
    snapshot=model.pipe.visual_tower.frontend.snapshot_runtime_state()
    try:
        decoded=native.decoded(model.rt,rec)
    finally:
        model.pipe.visual_tower.frontend.restore_runtime_state(snapshot)
    return plan,decoded,rec,noise[0]


def pad_position(geom):
    return geom.env.sim.data.geom_xpos[list(geom.trace.pads)].mean(axis=0).copy()


def cosine(x,y):
    return float(np.dot(x,y)/max(1e-12,float(np.linalg.norm(x)*np.linalg.norm(y))))


def writer(path):
    video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),20,(256,128))
    assert video.isOpened(),path
    return video


def put(video,frame):
    video.write(np.ascontiguousarray(frame[:,:,::-1]))


def chart(file,first,target,actual):
    image=Image.fromarray(first).resize((512,512),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(image)
    for path,color in ((target,'deepskyblue'),(actual,'orange')):
        path=np.clip(path,-2048,2048)*4
        draw.line([tuple(p) for p in path],fill=color,width=3)
        p=path[-1];draw.ellipse([*(p-4),*(p+4)],fill=color)
    draw.text((8,6),'Target (blue) | Executed (orange)',fill='white')
    image.save(file,quality=93)


@torch.inference_mode()
def rollout(out,model,case,index,env,start):
    folder=out/'val_step2000'/case['kind']/f"{case['task']}_{case['demo']}"/str(index)
    if (folder/'metrics.json').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    files=[folder/'real_dual_view.mp4',folder/'generated_dual_view.mp4']
    streams=[writer(f) for f in files]
    config=case['routes'][index]
    with np.load(mirror(config['path']),allow_pickle=False) as rec:plan={k:rec[k] for k in rec.files}
    try:
        obs=start.restore(env)
        current=extract_libero_rollout_observation(obs)
        geom=Geometry(env);contacts=ValContact(env,book=case['task']==9)
        calibration=camera(env)
        condition_hash=hashlib.sha256(physics(env).tobytes()+packed(current).tobytes()).hexdigest()
        initial=packed(current)
        for stream in streams:put(stream,initial)
        with patch.object(native,'OUT',folder),patch.object(native,'SEED',SEED):
            planner,req=native.first_request(model.rt,model.comp,case['demo'],'empty',current,task_id=case['task'])
        actual=[pad_position(geom)];eef=[state8(obs)[:3]]
        targets=np.asarray([geom.trace._pose(k)[0] for k in geom.names])
        motion_onsets={};track_rows=[];blocks=[]
        rgb_generated=[];rgb_sim=[]
        started=time.monotonic()
        for j in range(0,case['horizon'],16):
            if contacts.rows and contacts.rows[-1]['success']:break
            signal,target_uv=motion_at(model,geom,plan,j,calibration)
            first=first_latent(model,current)
            result,generated,rec,hash_=generate(model,signal,first,planner,req)
            observations=[current];executed=[];world_video=[packed(current)]
            for row in result.steps[:min(16,case['horizon']-j)]:
                control=np.clip(row.raw_action,-1,1)
                obs,_=contacts.execute(control)
                current=extract_libero_rollout_observation(obs)
                observations.append(current);executed.append(control)
                actual.append(pad_position(geom));eef.append(state8(obs)[:3])
                rgb=packed(current);world_video.append(rgb);put(streams[0],rgb)
                for i,name in enumerate(geom.names):
                    if name not in motion_onsets and np.linalg.norm(geom.trace._pose(name)[0]-targets[i])>=.025:
                        motion_onsets[name]=j+len(executed)
                success=contacts.rows[-1]['success']
                planner.artifacts.executed(control,current,timestep=j+len(executed),terminal=success,success=success)
                if success:break
            for video_frame in generated[1:1+len(executed)]:put(streams[1],video_frame)
            world_video=np.asarray(world_video)
            t=len(executed);now=min(j,len(plan['pad'])-1);end=min(j+t,len(plan['pad'])-1)
            requested=project(plan['pad'][end],calibration)-project(plan['pad'][now],calibration)
            executed_uv=safe_project(np.asarray(actual[-1]),calibration)-safe_project(np.asarray(actual[j]),calibration)
            uv0=safe_project(np.asarray(actual[j]),calibration)
            # OSC's translation block is a world-coordinate position-goal
            # increment. Sum commanded increments only for direction checks.
            controller=env.robots[0].controller
            command_xyz=np.sum([controller.scale_action(u[:6])[:3] for u in executed],axis=0)
            command_uv=safe_project(np.asarray(actual[j])+command_xyz,calibration)-uv0
            vision=track(generated[:1+t,:,:128],uv0) if ((uv0>=4)&(uv0<=123)).all() else None
            wrist_fit=wrist_response(np.stack([generated,np.repeat(generated[:1],17,axis=0)]),
                      np.stack([world_video,np.repeat(world_video[:1],17,axis=0)])) if t==16 else []
            frame_blob=len(blocks)
            blocks.append(dict(t=j,actions=np.asarray(executed).tolist(),noise_sha256=hash_,seconds=[rec['VTA'],rec['A']],
                target_2d_delta_px=requested.tolist(),actual_2d_delta_px=executed_uv.tolist(),generated_track_2d_px=vision,
                commanded_goal_delta_sum_m=command_xyz.tolist(),commanded_goal_2d_proxy_px=command_uv.tolist(),
                actual_world_eef_delta_m=(eef[-1]-eef[j]).tolist(),planned_world_pad_delta_m=(plan['pad'][end]-plan['pad'][now]).tolist(),
                signed_actual_2d=cosine(executed_uv,requested) if np.linalg.norm(requested)>2 else None,
                signed_generated_2d=cosine(vision,requested) if vision is not None and np.linalg.norm(requested)>2 else None,
                wrist_vs_executed=wrist_fit))
            if t==16:
                rgb_generated.append(generated);rgb_sim.append(world_video);track_rows.append(j)
            req=PlannerRequest(result.session,tuple(observations),tuple(executed),j,j+t,True,'val',frame_blob+1)
        actual=np.asarray(actual);eef=np.asarray(eef)
        expert=plan['pad'][np.minimum(np.arange(len(actual)),len(plan['pad'])-1)]
        actual_2d=safe_project(actual,calibration);ideal_2d=safe_project(expert,calibration)
        error=np.linalg.norm(actual-expert,axis=1)
        px=np.linalg.norm(actual_2d-ideal_2d,axis=1)
        e_path=folder/'target_vs_executed.jpg';chart(e_path,initial[:,:128],ideal_2d,actual_2d)
        np.savez_compressed(folder/'trace.npz',target_xyz=expert,actual_xyz=actual,eef_xyz=eef,ideal_uv=ideal_2d,actual_uv=actual_2d,
                            video_at=np.asarray(track_rows),generated=np.asarray(rgb_generated),real=np.asarray(rgb_sim))
        facts=contacts.summarize()
        write_json('blocks.json',blocks,folder)
        write_json('contacts.json',contacts.rows,folder)
        carry=None
        if case['kind']=='path':
            lo,hi=case['carry_span'];section=slice(lo,min(hi+1,len(actual)))
            if lo<len(actual):carry=dict(frames=len(error[section]),mean_3d_cm=100*float(error[section].mean()),mean_2d_px=float(px[section].mean()))
        actual_order=list(motion_onsets)
        expected=case['expected_order'][index] if case['kind']=='order' else None
        result=dict(kind=case['kind'],task=case['task'],demo=case['demo'],route=index,steps=len(actual)-1,horizon=case['horizon'],
            checkpoint=2000,condition_sha256=config['sha256'],same_initial_fingerprint=condition_hash,seed=SEED,success=facts['success'],
            forensics=facts,order_onsets=motion_onsets,actual_order=actual_order,target_order=expected,
            order_correct=actual_order==expected if expected else None,mean_timed_arm_error_m=float(error.mean()),
            mean_timed_2d_error_px=float(px.mean()),carry_alignment=carry,stage='completed' if facts['success'] else facts['failure'],
            timings=dict(sec=time.monotonic()-started,median_predict_s=np.median([b['seconds'] for b in blocks],axis=0).tolist()),
            generated_video=str(files[1]),execution_video=str(files[0]),overlay=str(e_path),blocks=str(folder/'blocks.json'),track=str(folder/'trace.npz'))
        write_json('metrics.json',result,folder)
        print('VAL_CLOSED',case['kind'],case['task'],case['demo'],index,result['success'],result['steps'],flush=True)
    finally:
        for stream in streams:stream.release()


def compare(case,routes):
    a,b=routes
    assert a['same_initial_fingerprint']==b['same_initial_fingerprint']
    x,y=[read(mirror(r['blocks'])) for r in routes]
    assert all(p['noise_sha256']==q['noise_sha256'] for p,q in zip(x,y))
    with np.load(mirror(a['track'])) as da,np.load(mirror(b['track'])) as db:
        lo,hi=case.get('carry_span',(0, max(a['steps'],b['steps'])))
        end=min(hi+1,len(da['actual_xyz']),len(db['actual_xyz']))
        sl=slice(lo,end)
        gap=np.linalg.norm(da['actual_xyz'][sl]-db['actual_xyz'][sl],axis=1)
        wanted=da['target_xyz'][sl]-db['target_xyz'][sl]
        real=da['actual_xyz'][sl]-db['actual_xyz'][sl]
        pixel=np.linalg.norm(da['actual_uv'][sl]-db['actual_uv'][sl],axis=1)
        response=float((wanted*real).sum()/max(float((wanted*wanted).sum()),1e-9)) if len(gap) else None
        wrist=[]
        for t in sorted(set(da['video_at'])&set(db['video_at'])):
            if case['kind']=='path' and (t+16<lo or t>hi):continue
            i=list(da['video_at']).index(t);j=list(db['video_at']).index(t)
            wrist.extend(wrist_response(np.stack([da['generated'][i],db['generated'][j]]),
                                        np.stack([da['real'][i],db['real'][j]])))
    external=[];actual=[];commands=[]
    for p,q in zip(x,y):
        if case['kind']=='path' and (p['t']+16<lo or p['t']>hi):continue
        wanted=np.asarray(p['target_2d_delta_px'])-q['target_2d_delta_px']
        if np.linalg.norm(wanted)<2:continue
        actual.append(cosine(np.asarray(p['actual_2d_delta_px'])-q['actual_2d_delta_px'],wanted))
        commands.append(cosine(np.asarray(p['commanded_goal_2d_proxy_px'])-q['commanded_goal_2d_proxy_px'],wanted))
        if p['generated_track_2d_px'] is not None and q['generated_track_2d_px'] is not None:
            external.append(cosine(np.asarray(p['generated_track_2d_px'])-q['generated_track_2d_px'],wanted))
    flipped=a['actual_order']==b['actual_order'][::-1] and len(a['actual_order'])==len(b['actual_order'])==2 if case['kind']=='order' else None
    wrist_fraction=float(np.average([p['response'] for p in wrist],weights=[p['pixels'] for p in wrist])) if wrist else None
    visual_cos=float(np.median(external)) if external else None
    executed_cos=float(np.median(actual)) if actual else None
    command_cos=float(np.median(commands)) if commands else None
    if visual_cos is None:
        evidence='External tracker lacked enough matched motion frames'
    elif visual_cos<.35 and (executed_cos is None or executed_cos<.35):
        evidence='Weak observed condition response'
    elif visual_cos>=.35 and (wrist_fraction is None or wrist_fraction<=0):
        evidence='External motion observed; wrist consistency weak or unmeasured'
    elif visual_cos>=.35 and command_cos is not None and command_cos<.35:
        evidence='Video response observed; Frozen A commands are misaligned'
    elif command_cos is not None and command_cos>=.35 and (executed_cos is None or executed_cos<.35):
        evidence='Decoded command aligned; physical execution deviates'
    elif visual_cos>=.35 and not all(r['success'] for r in routes):
        evidence='Directional response observed; native task predicate incomplete'
    else:
        evidence='Inspect paired trajectories and native goal predicates'
    return dict(task=case['task'],demo=case['demo'],kind=case['kind'],both_success=all(r['success'] for r in routes),
                both_correct_order=all(r['order_correct'] for r in routes) if case['kind']=='order' else None,
                order_flipped=flipped,common_frames=len(gap),max_separation_3d_cm=100*float(gap.max()) if len(gap) else None,
                mean_separation_3d_cm=100*float(gap.mean()) if len(gap) else None,
                max_separation_2d_px=float(pixel.max()) if len(pixel) else None,executed_displacement_response=response,
                external_generated_direction_cos=external,executed_2d_direction_cos=actual,wrist_generated_vs_executed=wrist,
                transport_diagnostic=dict(external_median_cos=visual_cos,executed_median_cos=executed_cos,
                                          commanded_median_cos=command_cos,wrist_projection=wrist_fraction,
                                          observation=evidence),routes=routes)


def run(out,shard,world):
    cases=lockfile(out)
    assert read(out/'val_order_physical_audit.json')['valid']
    assert read(out/'train_summary.json')['updates']==2000
    model=Model(out/'val_load'/str(shard),'cuda:0','cuda:1')
    assert model.restore(out/'checkpoint_2000.pt')==2000
    for case in cases[shard::world]:
        env=make_env({**case,'bddl':str(mirror(case['bddl']))})
        try:
            start=ClosedStart(env,case)
            for index in (0,1):rollout(out,model,case,index,env,start)
        finally:
            env.close()


def audit_start(out):
    cases=lockfile(out)
    records=[]
    for case in cases:
        env=make_env({**case,'bddl':str(mirror(case['bddl']))})
        try:
            start=ClosedStart(env,case)
            first=start.restore(env)
            env.step(np.array([0.,0.,0.,0.,0.,0.,-1.],dtype=np.float32))
            second=start.restore(env)
            assert np.array_equal(state8(first),state8(second))
            rgb=packed(extract_libero_rollout_observation(second))
            digest=hashlib.sha256(physics(env).tobytes()+rgb.tobytes()).hexdigest()
            records.append(dict(kind=case['kind'],task=case['task'],demo=case['demo'],shared_state_and_rgb_sha256=digest))
        finally:
            env.close()
    write_json('val_paired_start_audit.json',dict(passed=True,model_loaded=False,cases=records),out)


def summary(out):
    cases=lockfile(out);rows=[]
    for c in cases:
        folder=out/'val_step2000'/c['kind']/f"{c['task']}_{c['demo']}"
        rows.append(compare(c,[read(folder/str(i)/'metrics.json') for i in (0,1)]))
    aggregate={}
    for kind in ('order','path'):
        m=[p for p in rows if p['kind']==kind];assert len(m)==6
        aggregate[kind]=dict(both_success=sum(p['both_success'] for p in m),
                             task_success=sum(r['success'] for p in m for r in p['routes']),pairs=len(m),rollouts=2*len(m))
        if kind=='order':
            aggregate[kind].update(order_flips=sum(p['order_flipped'] for p in m),
                                   correct_both_order_and_success=sum(p['both_correct_order'] and p['both_success'] for p in m))
    write_json('val_closed_summary.json',dict(checkpoint=2000,aggregate=aggregate,pairs=rows,
        immutable_conditions_sha256=sha(out/'Val-v0-frozen/manifest.json'),eval_implementation_sha256=sha(Path(__file__))),out)
    from report_wan_robomaster_v0 import output
    output(out)
    print('FINAL_V0_CLOSED',aggregate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    p.add_argument('mode',choices=('seal','audit-start','run','summary'))
    p.add_argument('--shard',type=int,default=0);p.add_argument('--world',type=int,default=1)
    a=p.parse_args();out=a.out.resolve()
    if a.mode=='seal':seal(out)
    elif a.mode=='audit-start':audit_start(out)
    elif a.mode=='run':run(out,a.shard,a.world)
    else:summary(out)
