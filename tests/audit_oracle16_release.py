"""Reconstruct each carry gate from archived Val observations and pre-update progress."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np
from report_v05_oracle_scheduler import selected_failure
from v05_oracle_trajectory_scheduler import RULES,lost

def read(path):
    return json.loads(path.read_text())

def audit(old,base,out):
    result=[]
    specs=read(old/'sealed_protocol.json')['case_rules']
    for case in specs:
        kind,task,demo=case['case']
        for route,segments in enumerate(case['routes']):
            folder=old/'val_step2000'/kind/f'{task}_{demo}'/str(route)
            schedule=read(folder/'oracle_schedule.json')
            physical=read(folder/'scheduler_physics.json')
            m=read(folder/'metrics.json')
            if selected_failure(physical,schedule,m)!='已抓起，未通过释放区门控':continue
            name=next(n for n,r in physical['targets'].items() if not r['final_object_predicate'])
            q=next(s for s in segments if s['name']==name)
            k=next(i for i,g in enumerate(m['forensics']['goals']) if g['goal'][1]==name)
            trace=read(folder/'contacts.json')
            blocks=schedule['blocks']
            with np.load(base/'Val-v0-frozen'/f'{kind}_{task}_{demo}_{route}.npz') as plan:
                refobj=plan['object'][q['last_interacting']]
                refpad=plan['pad'][q['last_interacting']]
            gates=[]; measurements=[]
            for i,b in enumerate(blocks):
                if b['target']!=name or b['stage']!='carry':continue
                end=blocks[i+1]['t'] if i+1<len(blocks) else len(trace)
                for r in trace[b['t']:end]:
                    measurements.append((r['goal_xy_m'][k]*100,r['t'],100*np.linalg.norm(r['pad_world']-refpad)))
                if i+1==len(blocks):continue
                r=trace[end-1]
                delta=np.asarray(r['object_world'][name])-refobj
                rejected=[]
                if lost(trace[:end],name):rejected.append('lost')
                if np.linalg.norm(delta[:2])>RULES['release_xy_m']:rejected.append('objectXY')
                if abs(delta[2])>RULES['release_z_m']:rejected.append('objectZ')
                if np.linalg.norm(r['pad_world']-refpad)>RULES['release_pad_m']:rejected.append('pad')
                if set(q['waypoints'])-set(b['visited_carry_waypoints']):rejected.append('waypoint')
                if b['ref_begin']<max(q['carry'],q['release']-RULES['progress_jump']):rejected.append('progress')
                gates.append(dict(t=end,blocked=rejected,near_container=r['near_goal'][k],object_goal_xy_cm=r['goal_xy_m'][k]*100))
            result.append(dict(case=[kind,task,demo,route],object=name,stable_lift=physical['targets'][name]['first_stable_lift'],
                 closest=min(measurements) if measurements else None,checked=gates,release=any(b['stage']=='release' and b['target']==name for b in blocks),
                 visited=sorted({b['stage'] for b in blocks if b['target']==name})))
    assert len(result)==10
    (out/'gate_audit.json').write_text(json.dumps(result,indent=2))
    for r in result:
        print(r['case'],r['object'],r['closest'],r['visited'],Counter(tuple(e['blocked']) for e in r['checked']))
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
