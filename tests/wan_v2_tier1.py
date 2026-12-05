"""Prepare fixed operation rollouts and evaluate state changes outside the policy."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from idm_book_data import Demo
from eval_wan_robomaster_v0_closed import make_env,state8
from evaluate_wan_v1 import write_video
from wan_action_physics_exact import Window
from v05_oracle_trajectory_scheduler import PhysicalEvidence,stable,placed
from wan_v2_assess import current_views,load_model
from wan_v2_runtime import Operation,OracleMask
from wan_v2_train_geometry import xml_camera,pad_positions,project
from wan_v2_val_intents import FROZEN


def index_cases():
    return {(r['task'],r['demo']):r for r in json.loads((FROZEN/'manifest.json').read_text())['cases']}


def seal(out):
    records=json.loads((out/'local44.json').read_text());cases=index_cases();pool=defaultdict(list)
    # One registered expert event per object identity and episode, no model predictions.
    events={}
    for rec in records:
        ref=json.loads(Path(rec['registration']).read_text())
        events.setdefault((ref['task'],ref['demo'],ref['target'],ref['close_event']),ref)
    allowed_anchors={(r['task'],r['demo'],r['start']) for r in records}
    from wan_v2_seal_local import PRIOR
    all_registration=[json.loads((PRIOR/f'{k}.json').read_text()) for k in json.loads((PRIOR/'seal.json').read_text())]
    unavailable={(r['task'],r['demo'],r['start']) for r in all_registration if not r['eligible']}
    pairs=json.loads((out/'Val-v2-spatial.json').read_text())['pairs']
    for (task,demo,target,close),base in sorted(events.items()):
        c=cases[task,demo];d=Demo(demo,raw=Path(c['hdf5']),load_images=False)
        plan=next(p['branches'][0] for p in pairs if (p['task'],p['demo'])==(task,demo))
        release=base['release_event']
        options={'far_pick':max(0,close-40),'near_pick':max(0,close-4),
                 'transport':(close+release)//2,'place':max(close,release-6)}
        env=make_env(c)
        try:
            for kind,t in options.items():
                if any(task==a and demo==b and abs(t-start)<=16 for a,b,start in unavailable):
                    continue
                if t+16>=len(d.states)-1:continue
                with (out/'tier1_candidate_access.jsonl').open('a') as access:
                    print(json.dumps(dict(task=task,demo=demo,start=t,kind=kind,previously_registered=(task,demo,t) in allowed_anchors)),file=access)
                w=object.__new__(Window);row=dict(base,start=t)
                w.initialize_anchor(env,c,d,row)
                q=w.q;pad=pad_positions(q).mean(0);xyz=w.positions[w.geom.names.index(target)]
                if not np.isfinite(pad).all():raise ValueError('invalid anchor')
                gap=float(np.linalg.norm(pad-xyz))
                mask=np.unpackbits(w.geom.read()[2],axis=-1,count=128)[1+w.geom.names.index(target)]
                if not mask.any():continue
                if kind=='far_pick' and gap<.06 or kind=='near_pick' and gap>.06:continue
                if kind in ('transport','place'):
                    evidence=PhysicalEvidence(env,book=task==9)
                    # Held preconditions are independently validated using the matched expert actions.
                    if t+16>len(d.actions)-1:continue
                    for cmd in d.actions[t+1:t+5]:evidence.execute(cmd)
                    if sum(r['targets'][target]['bilateral'] for r in evidence.rows)<3:continue
                source=next(o for o in plan if o['object']==target and o['operation']==('Pick' if kind.endswith('pick') else 'Place'))
                intent={**source}
                if kind=='transport':
                    path=np.asarray(intent['path']);intent.update(terminal='CLOSE',path=path.tolist())
                rec=dict(task=task,demo=demo,start=t,close_event=close,release_event=release,kind=kind,target=target,
                         anchor_sha256=sha256(w.state.tobytes()).hexdigest(),intent=intent,
                         start_pad_object_cm=gap*100,horizon=min(c['horizon'],max(64,release-t+96)))
                pool[kind].append(rec)
        finally:env.close()
    selected=[r for kind,rows in pool.items() for r in rows[:12]]
    result=dict(rules=dict(far_min_cm=6,near_max_cm=6,transport_goal_px=5,terminal_hold_controls=4,
                           early_close_distance_cm=6,stall_threshold_px=1,selection='sorted task/demo/object/close within each stratum'),
                candidates={k:len(v) for k,v in pool.items()},operations=selected)
    path=out/'tier1.json';path.write_text(json.dumps(result,indent=2))
    (out/'tier1.sha256').write_text(sha256(path.read_bytes()).hexdigest()+'  '+path.name+'\n')
    print(result['candidates'],Counter(r['kind'] for r in selected))


def evaluate(out,step,rank,world):
    import torch
    rt=load_model(out,step,torch.device('cuda'))
    cases=index_cases();manifest=json.loads((out/'tier1.json').read_text())
    for idx,r in enumerate(manifest['operations']):
        if idx%world!=rank:continue
        case=cases[r['task'],r['demo']];env=make_env(case);d=Demo(r['demo'],raw=Path(case['hdf5']),load_images=False)
        root=out/f'eval_{step:04d}'/'tier1'/str(idx);root.mkdir(parents=True,exist_ok=False)
        try:
            w=object.__new__(Window);w.initialize_anchor(env,case,d,r);obs=w.restore()
            assert sha256(w.state.tobytes()).hexdigest()==r['anchor_sha256']
            cam=xml_camera(d.xml);op=Operation.from_record(r['intent']);target=op.object_id
            evidence=PhysicalEvidence(env,book=r['task']==9);mask=OracleMask(env.sim)
            evidence.initial=w.initial
            history=[];real=[];gen=[];events=[];first_close=None;first_contact=None;chunk=0
            while len(history)<r['horizon']:
                before=len(history);views=current_views(obs)
                commands,_,images=rt.predict(views,state8(obs),mask.mask(target),cam,op,173+2*chunk)
                for cmd in commands[:r['horizon']-len(history)]:
                    obs,_=evidence.execute(np.clip(cmd,-1,1))
                    state=evidence.rows[-1];t=len(history)+1
                    xyz=np.asarray(state['pad_world']);obj=np.asarray(state['object_world'][target])
                    uv,_=project(xyz,*cam);dist=float(np.linalg.norm(xyz-obj)*100)
                    contact=state['targets'][target]['touched'] if 'touched' in state['targets'][target] else state['targets'][target]['touch']
                    if contact and first_contact is None:first_contact=t
                    if cmd[-1]>0 and first_close is None:first_close=dict(t=t,distance_cm=dist)
                    held=bool(stable(evidence.rows,target) and state['targets'][target]['lift'])
                    end_px=float(np.linalg.norm(uv-np.asarray(op.path[-1])))
                    ok=held if r['kind'].endswith('pick') else (bool(held and end_px<=5) if r['kind']=='transport' else placed(evidence.rows,target,evidence))
                    history.append(dict(t=t,held=held,goal=ok,uv=uv.tolist(),endpoint_px=end_px,
                                        distance_cm=dist,grip=float(cmd[-1]),contact=bool(contact),collision_n=state['peak_n']))
                    if ok:events.append(t)
                    real.append(np.concatenate(current_views(obs),axis=1))
                gen.extend(images[1:len(history)-before+1]);chunk+=1
                if len(history)>=4 and all(x['goal'] for x in history[-4:]):break
            write_video(root/'generated_executed.mp4',np.concatenate((gen,real),axis=1))
            (root/'metrics.json').write_text(json.dumps(dict(kind=r['kind'],first_hit=events[0] if events else None,
                final=history[-1]['goal'],first_close=first_close,first_contact=first_contact,history=history,
                mask='Perception-Oracle Mask; fixed intent throughout'),default=lambda x:np.asarray(x).tolist()))
        finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--step',type=int);p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=1);a=p.parse_args()
    if a.step is None:seal(a.out)
    else:evaluate(a.out,a.step,a.rank,a.world)
