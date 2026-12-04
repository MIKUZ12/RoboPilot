"""Paired fixed/adaptive evaluation using the unchanged V0.5 planner and simulator."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch

import eval_wan_robomaster_v0_closed as ev
from audit_wan_robomaster_v05_scheduler import read_plan
from idm_book_data import ROOT, write_json
from probe_wan_robomaster_replay import project
from v05_oracle_trajectory_scheduler import (
    RULES, PhysicalEvidence, Scheduler, build_local, near_release, placed, sealed_geometry, stable, stages,
)
from wan_robomaster_v0_data import mirror, read, sha


def identity(base,post,out):
    cases=ev.lockfile(base)
    chk=post/'checkpoint_2000.pt'
    cfg=read(post/'protocol.json')
    assert cfg['cfg']==1. and cfg['producer_text']==[''] and cfg['consumer_text'] is None
    assert cfg['val_seed']==173 and read(post/'train_summary.json')['updates']==2000
    original=read(post/'val_closed_summary.json')
    assert sha(Path(ev.__file__))==cfg['code']['eval_wan_robomaster_v0_closed.py']==original['eval_implementation_sha256']
    assert sha(Path(ev.__file__).with_name('train_wan_robomaster_v0_fm.py'))==cfg['code']['train_wan_robomaster_v0_fm.py']
    digest=sha(chk)
    archived=next(x for x in read(post/'tos_archive_final.json')['verified'] if x['uri'].endswith('/checkpoint_2000.pt'))
    assert digest==archived['sha256'] and chk.stat().st_size==archived['bytes']
    for repo,v in read(base/'protocol.json')['git'].items():
        cmd=['git','-C',str(ROOT/'code'/repo)]
        assert subprocess.check_output(cmd+['rev-parse','HEAD'],text=True).strip()==v['head']
        assert hashlib.sha256(subprocess.check_output(cmd+['diff','HEAD','--'])).hexdigest()==v['dirty_diff_sha256']
    manifest_path=base/'Val-v0-frozen/manifest.json'
    assert sha(manifest_path)==original['immutable_conditions_sha256']==sha(post/'Val-v0-frozen/manifest.json')
    rows=[]
    for case,parent in zip(cases,original['pairs'],strict=True):
        assert (case['kind'],case['task'],case['demo'])==(parent['kind'],parent['task'],parent['demo'])
        plans=[read_plan(case,i) for i in (0,1)]
        ranges=sealed_geometry(case,plans)
        for i,(g,r) in enumerate(zip(ranges,parent['routes'],strict=True)):
            assert r['condition_sha256']==case['routes'][i]['sha256'] and r['route']==i and r['horizon']==case['horizon']
            assert r['seed']==173 and r['checkpoint']==2000
            for q in stages(plans[i],case,plans[1-i] if case['kind']=='path' else None):
                for phase,(lo,hi) in q.visits().items():
                    for shift in (np.zeros(3),np.array([.11,-.07,.07])):
                        build_local(plans[i],q,phase,lo,hi,plans[i]['pad'][lo]+shift,
                              plans[i]['object'][lo]+shift,phase in ('carry','release'))
        rows.append(dict(case=[case['kind'],case['task'],case['demo']],routes=ranges,
                         horizon=case['horizon'],condition_sha256=[r['sha256'] for r in case['routes']]))
    payload=dict(name='Oracle State-Adaptive Trajectory Scheduler',
        rules=RULES,frozen_at='before any adaptive model evaluation',seed=173,cfg=1.,producer_text=[''],consumer_text=None,
        weights=str(chk),checkpoint_sha256=digest,frozen_conditions_sha256=sha(manifest_path),
        unchanged_rollout_code_sha256=sha(Path(ev.__file__)),scheduler_sha256=sha(Path(__file__).with_name('v05_oracle_trajectory_scheduler.py')),
        state_fields=['current finger-pad midpoint (3D, identical frame as reference pad path)',
                      'current target center (3D)','finger qpos absolute sum',
                      'actual bilateral fingerpad contact aggregated per control','native predicates for previously handled objects'],
        comparison='only replace motion_at; frozen actions and original metrics',
        no_extra_actions=True, case_rules=rows)
    write_json('sealed_protocol.json',payload,out)
    write_json('baseline_identity.json',dict(archived_checkpoint=archived,
        fixed_summary_sha256=sha(post/'val_closed_summary.json'),eligible_cases=24,
        protocol_seed_and_cfg_match=True, fixed_timing_ref_inputs_match=True,
        runtime_git_match=True,baseline=str(post)),out)
    print('SEALED_ORACLE',sha(out/'sealed_protocol.json'),flush=True)


def window_records(rows, route, controller):
    assign={}
    for x in controller['blocks']:
        for t in range(x['t']+1,min(x['t']+17,len(rows)+1)):
            assign[t]=(x['target'],x['stage'])
    assert len(assign)==len(rows)
    return assign


def fixed_schedule(rows,plan,segments,contact):
    blocks=[];violations=[];previous=None
    for t in range(0,len(rows),16):
        k=min(t+1,len(plan['pad'])-1)
        q=next((q for q in segments if q.start<=k<=q.end),segments[-1])
        stage='approach' if k<q.grasp else 'grasp' if k<q.carry else 'carry' if k<q.release else 'release'
        hist=rows[max(0,t-8):t]
        if (q.name,stage)!=previous:
            if stage=='carry' and not stable(hist,q.name):
                violations.append(dict(t=t,target=q.name,kind='carry_without_consecutive_grip'))
            if stage=='release' and (not hist or not near_release(plan,q,np.asarray(hist[-1]['pad_world']),
                                                                   np.asarray(hist[-1]['object_world'][q.name]))):
                violations.append(dict(t=t,target=q.name,kind='release_outside_neighbourhood'))
            if previous and previous[0]!=q.name and not placed(hist,previous[0],contact):
                violations.append(dict(t=t,target=q.name,kind='object_advanced_before_release_verified'))
        previous=(q.name,stage)
        blocks.append(dict(t=t,target=q.name,stage=stage,reconnect_controls=0))
    return dict(blocks=blocks,transitions=[],retries=[],phase_jump_violations=len(violations),violations=violations)


def physical_metrics(rows,plan,segments,contact,calibration,controller,native):
    labels=window_records(rows,native,controller)
    n=RULES['static_contact_controls']
    observed={}
    for q in segments:
        name=q.name
        initial=np.asarray(contact.initial[name][0])
        approach_hits=[]; grip=[]; lifted=[]; release=[]; holding_dist=[]
        for i,r in enumerate(rows,1):
            history=rows[max(0,i-n):i]
            hit=r['targets'][name]
            if hit['touch']:
                approach_hits.append(i)
            has_grip=stable(history,name)
            if has_grip: grip.append(i)
            height=r['object_world'][name][2]-initial[2]
            if has_grip and height>=RULES['lift_metric_m']:
                lifted.append(i)
            if grip and placed(history,name,contact):
                release.append(i)
            if labels[i]==(name,'carry') and has_grip and height>=RULES['lift_metric_m']:
                refs=plan['pad'][q.carry:q.release+1]
                actual=np.asarray(r['pad_world'])
                diff=np.linalg.norm(refs-actual,axis=1)
                k=int(diff.argmin())
                dx=project(np.stack([actual,refs[k]]),calibration)
                holding_dist.append((100*float(diff[k]),float(np.linalg.norm(dx[0]-dx[1]))))
        error=np.asarray(holding_dist)
        inds=[j for j,g in enumerate(contact.goals) if g[1]==name]
        observed[name]=dict(first_contact=approach_hits[0] if approach_hits else None,
           first_stable_grip=grip[0] if grip else None, first_stable_lift=lifted[0] if lifted else None,
           lift_steps=len(lifted), first_successful_release=release[0] if release else None,
           final_object_predicate=all(rows[-1]['goals'][j] for j in inds),
           native_bilateral_lift=any(r['targets'][name]['lift'] for r in rows),
           held_carry_controls=len(error),held_carry_3d_cm=float(error[:,0].mean()) if len(error) else None,
           held_carry_2d_px=float(error[:,1].mean()) if len(error) else None)
    expected=segments[0].name
    onset=sorted((v['first_contact'],k) for k,v in observed.items() if v['first_contact'] is not None)
    first_names=[name for t,name in onset if t==onset[0][0]] if onset else []
    stage_counts=Counter(b['stage'] for b in controller['blocks'])
    retry=Counter()
    for (_,stage,_),v in controller['retries']:
        retry[stage]+=v
    reconnect=[100*b['reconnect_pad_m'] for b in controller['blocks'] if b['reconnect_controls']]
    return dict(first_intended_target=expected,first_contact_targets=first_names,
       first_target_correct=first_names==[expected],targets=observed,
       time_out=not native['success'] and len(rows)==native['horizon'],
       stage_blocks=dict(stage_counts),stage_retries=dict(retry),retry_total=sum(retry.values()),
       phase_jump_violations=controller['phase_jump_violations'],
       reanchored_blocks=len(reconnect),mean_reconnect_cm=float(np.mean(reconnect)) if reconnect else None,
       max_reconnect_cm=max(reconnect) if reconnect else None)


def grid(case,folder):
    trace=folder/'trace.npz'
    from PIL import Image, ImageDraw
    with np.load(trace,allow_pickle=False) as f:
        stamps=f['video_at']; actual=f['real']; generated=f['generated']
    ids=np.rint(np.linspace(0,len(stamps)-1,min(6,len(stamps)))).astype(int)
    if not len(ids):return
    canvas=Image.new('RGB',(256*len(ids),296),'#152331')
    pen=ImageDraw.Draw(canvas)
    for col,k in enumerate(ids):
        x=256*col
        pen.text((x+4,4),f"t={stamps[k]+12} generated",fill='white')
        canvas.paste(Image.fromarray(generated[k,12]),(x,19))
        pen.text((x+4,151),f"t={stamps[k]+12} executed",fill='white')
        canvas.paste(Image.fromarray(actual[k,12]),(x,165))
    canvas.save(folder/'scheduler_dual_view.jpg',quality=93)


def baseline_replay(post,out,case,route,env,start,plan,segments):
    key=(case['kind'],f"{case['task']}_{case['demo']}",str(route))
    old=post.joinpath('val_step2000',*key)
    folder=out.joinpath('fixed_reconstructed',*key)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'scheduler_physics.json').exists():
        return
    native=read(old/'metrics.json'); archived=read(old/'contacts.json')
    obs=start.restore(env)
    digest=hashlib.sha256(ev.physics(env).tobytes()+ev.packed(ev.extract_libero_rollout_observation(obs)).tobytes()).hexdigest()
    assert digest==native['same_initial_fingerprint']
    evidence=PhysicalEvidence(env,book=case['task']==9)
    with np.load(old/'trace.npz',allow_pickle=False) as trace:
        saved=trace['actual_xyz']
        positions=[ev.pad_position(ev.Geometry(env))]
        for row in archived:
            evidence.execute(np.asarray(row['action'],dtype=float))
            r=evidence.rows[-1]
            for k in ('t','success','goals','peak_pair'):
                assert r[k]==row[k],(key,row['t'],k)
            for name in r['targets']:
                for flag in ('touch','bilateral','lift'):
                    assert r['targets'][name][flag]==row['targets'][name][flag],(key,row['t'],flag)
            positions.append(r['pad_world'])
        error=float(np.abs(np.asarray(positions)-saved).max())
        assert error<1e-8,(key,error)
    cal=ev.camera(env)
    schedule=fixed_schedule(evidence.rows,plan,segments,evidence)
    data=physical_metrics(evidence.rows,plan,segments,evidence,cal,schedule,native)
    write_json('replayed_physics.json',evidence.rows,folder)
    write_json('trajectory_clock.json',schedule,folder)
    write_json('scheduler_physics.json',{**data,'replayed_pad_max_abs_m':error,'original_contacts_and_goals_match':True},folder)
    print('FIXED_REPLAY',*key,error,flush=True)


def run(base,post,out,shard,world,mode):
    cfg=read(out/'sealed_protocol.json')
    assert RULES==cfg['rules'] and sha(Path(__file__).with_name('v05_oracle_trajectory_scheduler.py'))==cfg['scheduler_sha256']
    cases=ev.lockfile(base)
    if mode=='adaptive':
        consumer='cuda:1' if torch.cuda.device_count()>1 else 'cuda:0'
        model=ev.Model(out/'load'/str(shard),'cuda:0',consumer)
        assert model.restore(Path(cfg['weights']))==2000
        model.mod.eval().requires_grad_(False)
        model.pipe.eval().requires_grad_(False)
        assert not any(p.requires_grad for p in model.params)
    for case in cases[shard::world]:
        plans=[read_plan(case,i) for i in (0,1)]
        env=ev.make_env({**case,'bddl':str(mirror(case['bddl']))})
        try:
            start=ev.ClosedStart(env,case)
            for i,plan in enumerate(plans):
                alternate=plans[1-i] if case['kind']=='path' else None
                if mode=='replay':
                    baseline_replay(post,out,case,i,env,start,plan,stages(plan,case,alternate))
                    continue
                key=(case['kind'],f"{case['task']}_{case['demo']}",str(i))
                folder=out.joinpath('val_step2000',*key)
                if (folder/'scheduler_physics.json').exists():
                    continue
                if (folder/'metrics.json').exists():
                    obs=read(folder/'metrics.json')
                    schedule=read(folder/'oracle_schedule.json')
                    start.restore(env)
                    evidence=PhysicalEvidence(env,book=case['task']==9)
                    evidence.rows=read(folder/'contacts.json')
                    stats=physical_metrics(evidence.rows,plan,stages(plan,case,alternate),
                                           evidence,ev.camera(env),schedule,obs)
                    grid(case,folder)
                    write_json('scheduler_physics.json',stats,folder)
                    continue
                controller=Scheduler(case,plan,alternate)
                def bind(*args,**kwargs):
                    evidence=PhysicalEvidence(*args,**kwargs)
                    controller.attach(evidence)
                    return evidence
                with patch.object(ev,'motion_at',controller.condition),patch.object(ev,'ValContact',bind):
                    ev.rollout(out,model,case,i,env,start)
                obs=read(folder/'metrics.json')
                reference=read(post.joinpath('val_step2000',*key,'metrics.json'))
                assert all(reference[k]==obs[k] for k in ('same_initial_fingerprint','horizon','condition_sha256','seed'))
                assert all(a['noise_sha256']==b['noise_sha256'] for a,b in zip(read(Path(obs['blocks'])),
                                                                                  read(Path(reference['blocks']))))
                schedule=controller.output()
                write_json('oracle_schedule.json',schedule,folder)
                stats=physical_metrics(controller.contacts.rows,plan,controller.segments,controller.contacts,
                                       ev.camera(env),schedule,obs)
                grid(case,folder)
                write_json('scheduler_physics.json',stats,folder)
                print('ADAPTIVE_DONE',*key,obs['success'],stats['retry_total'],flush=True)
        finally:
            env.close()


if __name__=='__main__':
    cli=ArgumentParser()
    for key in ('base','post','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('mode',choices=('seal','replay','adaptive','summary'))
    cli.add_argument('--shard',type=int,default=0)
    cli.add_argument('--world',type=int,default=1)
    a=cli.parse_args()
    args=(a.base.resolve(),a.post.resolve(),a.out.resolve())
    if a.mode=='seal':
        identity(*args)
    elif a.mode=='summary':
        from report_v05_oracle_scheduler import summary
        summary(*args)
    else:
        run(*args,a.shard,a.world,a.mode)
