"""Read complete Train archives and construct non-Oracle intent hypotheses and evidence tiers."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import re
import sqlite3

import h5py
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from idm_book_sim import ASSETS
from v2_event_final_build import read_episode
from v21_build_operations import CATALOG, ADMITTED, BASE, EVENTS, OLD, GOALS, settings
from v21_pre_audit_motion import digest, lines, count_true
from wan_v2_event_contract import condition_path, project_expanded
from wan_v2_train_geometry import pad_positions

BASE_DIR=Path('/ML-vePFS/novel_rd/jesse/experiments/v21-composable-3oMMrQPq')
REV=BASE_DIR/'mode-mapping-revision-D2SNLIJ4'
LENS=(16,32,48,64)
HINGE={'microwave_1':'Close the microwave door.',
       'white_cabinet_1_bottom_region':'Close the bottom drawer of the cabinet.'}
KNOB='flat_stove_1'
SUBTEXT='Turn the stove knob to the ON position.'
SOURCE_DATA={}
OLD_MODE={}
LANG={}


def binary_runs(x):
    starts=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1]
    return [(int(a),int(b),int(x[a])) for a,b in zip(starts,np.r_[starts[1:],len(x)],strict=True)]


def bit_runs(x):
    edges=np.flatnonzero(np.diff(np.r_[False,x,False]))
    return [(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2],strict=True)]


def task_text(row):
    bddl=ASSETS/'bddl_files/libero_10'/(Path(row['raw']).name.removesuffix('_demo.hdf5')+'.bddl')
    language=re.search(r'\(:language ([^)]*)\)',bddl.read_text())[1]
    return language,str(bddl)


def startup():
    plan,release=settings()
    for r in CATALOG.values():
        if r['source']=='expert' and r['task'] not in LANG:LANG[r['task']]=task_text(r)
    with sqlite3.connect(f'file:{REV/"operations.sqlite"}?mode=ro',uri=True) as db:
        for record, in db.execute("SELECT record FROM operation WHERE pool='D0'"):
            d=json.loads(record)
            OLD_MODE[d['legacy_id']]=d
    return plan,release


def observable_response(width,s,e,sign):
    """A proposed grip-change observation; does not prove physical contact/hold."""
    if e-s<3:return None
    tail=np.median(width[max(s+1,e-2):e+1])
    change=float((width[s]-tail)*sign)
    if change<=0:return None
    seq=(width[s+1:e+1]-width[s])*-sign
    found=np.flatnonzero(seq>=change*.9)
    if not len(found):return None
    t=int(s+1+found[0])
    return dict(t=t,command=s,command_end=e,mode='GRASP' if sign>0 else 'RELEASE',
                observed_response_mm=change*1000,late_width_mm=1000*float(tail),
                confidence='kinematic_proposal_needs_RGB_or_other_observed_outcome')


def rgb_summary(f,indices):
    """Small, generic visual evidence. No object pose, contact, segmentation or predicate input."""
    ids=sorted({max(0,min(int(x),len(f['actions']))) for x in indices})
    result={}
    for name in ('agentview_rgb','eye_in_hand_rgb'):
        frames=f[name][ids,::8,::8,:].astype(np.float32)
        result[name]={str(t):dict(rgb_mean=frames[k].mean((0,1)).tolist(),
           coarse_rgb_delta_from_previous=None if not k else float(np.abs(frames[k]-frames[k-1]).mean())) for k,t in enumerate(ids)}
    return result


def independent_kind(sign,width,s,e,task):
    sg=sign[s:e]
    changes=np.flatnonzero(np.diff(sg)!=0)+s+1
    final=sg[-1]
    narrowing=float((width[s]-np.min(width[s:e+1]))*1000)
    widening=float((width[e]-np.min(width[s:e+1]))*1000)
    if np.all(sg<0):
        if task in (1,2):
            # A task verb alone cannot prove a particular all-OPEN interval closed the fixture.
            return 'MOVE_OPEN','observed_CONTINUOUS_OPEN_interaction_target_requires_RGB_confirmation'
        return 'MOVE_OPEN','observed_CONTINUOUS_OPEN'
    if np.all(sg>0):
        return 'MOVE_CLOSED','observed_CONTINUOUS_CLOSE_boundary_may_contain_grasp_needs_RGB'
    if len(changes)==1 and final>0 and narrowing>0:
        return 'GRASP','closing_response_goal_or_hold_requires_RGB'
    if len(changes)==1 and final<0 and widening>0:
        return 'RELEASE','opening_response_detachment_requires_RGB'
    return None,'multiple_commands_or_unverified_motion_intent'


def path_record(uv):
    features=condition_path(uv)
    return (features[:,:2]*127).tolist()


def motion_descriptor(width,xyz,uv,rot,s,e):
    d=np.diff(xyz[s:e+1],axis=0)
    speed=np.linalg.norm(d,axis=1)*20
    early=float(np.median(speed)); last=float(speed[-1])
    angle=(rot[s:e].inv()*rot[s+1:e+1]).magnitude()
    if len(speed)>=3:
        slope=float(np.polyfit(np.arange(min(5,len(speed))),speed[-5:],1)[0])
    else:slope=None
    # Descriptive bins only, identical in intent to prior V2.1 endpoint audit.
    k='low_terminal_speed_with_deceleration' if early and last<=.5*early and slope is not None and slope<0 else 'continuing_motion_or_inconclusive'
    return dict(travel_m=float(speed.sum()/20), displacement_m=float(np.linalg.norm(d.sum(0))),
                displacement_px=float(np.linalg.norm(uv[e]-uv[s])), travel_px=float(np.linalg.norm(np.diff(uv[s:e+1],axis=0),axis=1).sum()),
                rotation_deg=float(np.rad2deg((rot[s].inv()*rot[e]).magnitude())),
                rotation_arc_deg=float(np.rad2deg(angle.sum())),initial_speed_m_s=float(speed[0]),
                final_speed_m_s=last,final_over_median=last/early if early else None,
                terminal_speed_slope=slope,terminal_behavior=k,initial_width_mm=float(width[s]*1000),final_width_mm=float(width[e]*1000))


def binding(o,task):
    """Local language belongs only to demonstrated interactions with an already-bound target."""
    name=o.get('object')
    op=o.get('operation')
    if name==KNOB and task in (0,3):
        return 'UNKNOWN',None,'rotation_candidate_revise_after_RGB'
    if name in HINGE and op in ('MOVE','PLACE'):
        # It must actually be the closure segment. A grasp of the handle does not bind this instruction.
        return 'UNKNOWN',None,'fixture_candidate_needs_local_RGB'
    if op=='PICK' and name:
        # Local instruction rendered from allowed target alias; original instruction may only imply grasp.
        return 'BOTH',f'Grasp the {object_phrase(name,task)}.','portable_grasp_phrase_bound_to_historical_named_interaction'
    if op=='PLACE' and (o.get('event') or {}).get('event')=='RELEASE_COMPLETE' and name:
        return 'BOTH',f'Release the {object_phrase(name,task)}.','physical_release_phrase_bound_to_audited_event'
    return 'PATH',None,'spatial_or_open_close_operation'


def object_phrase(name,task):
    aliases={'cream_cheese_1':'cream cheese box','butter_1':'butter','white_yellow_mug_1':'yellow and white mug',
             'porcelain_mug_1':'white mug','akita_black_bowl_1':'black bowl','black_book_1':'book',
             'alphabet_soup_1':'alphabet soup can','tomato_sauce_1':'tomato sauce can','chocolate_pudding_1':'chocolate pudding',
             'moka_pot_1':'first moka pot' if task==3 else 'moka pot','moka_pot_2':'second moka pot'}
    return aliases.get(name,name.removesuffix('_1').replace('_',' '))


def proposed_retry(row,sign,width,xyz,uv,obs_events,old_events,admitted,uv_ok):
    """First generate retry hypotheses from gripper traces, then attach optional identity evidence."""
    chain=[]
    raw=binary_runs(sign)
    for k in range(1,len(raw)-2):
        a,b,sg=raw[k];u,v,reopen=raw[k+1];m,n,final=raw[k+2]
        if (sg,reopen,final)!=(1,-1,1):continue
        previous=next((z for z in obs_events if z['command']==u and z['mode']=='RELEASE'),None)
        later=next((z for z in obs_events if z['command']==m and z['mode']=='GRASP'),None)
        if previous is None or later is None:continue
        f=later['t']
        displacement=float(np.linalg.norm(xyz[b]-xyz[f]))
        pix=float(np.linalg.norm(uv[b]-uv[f])) if bool(uv_ok[b] and uv_ok[f]) else None
        first=next((ev for ev in old_events if ev.get('command')==a and ev['event'] in ('FAILED_GRASP','UNVERIFIED_GRASP')
                    and ev.get('open_command')==u),None)
        later_verified=next((ev for ev in old_events if ev.get('command')==m and ev['event']=='GRASP_COMPLETE'),None)
        identity=bool(first and later_verified and first.get('object') is not None and first['object']==later_verified['object'])
        next_anchor=next((o for o in admitted if o['operation']=='PICK' and later_verified and o['end']==later_verified['t']
                          and o['object']==later_verified['object']),None)
        begin=raw[k-1][0]
        stop=later_verified['t'] if later_verified else f
        touch_other=any(q['event'] in ('GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD','GOAL_COMPLETE_TARGET_SUPPORTED')
                        and begin<q['t']<stop for q in old_events)
        matches=dict(source=row['source'],row=row['row'],task=row['task'],episode=row['episode'],start=begin,end=stop,
              first_close=a,first_reopen=u,next_close=m,next_observed_response=f,attempt_endpoint_delta_m=displacement,
              attempt_endpoint_delta_px=pix,first_failure_aux=first,final_grasp_aux=later_verified,
              same_target_aux=identity,confirmed_single_intent=bool(identity and next_anchor and not touch_other),
              prior_clean_grasp=next_anchor['id'] if next_anchor else None,
              status='candidate_only_until_review',independent_proposal='close_open_close_with_real_proprio_response')
        # Locate a redundant seam in the measured first approach and the final re-approach.
        # No direct line is imposed and no video/actions are removed.
        if matches['confirmed_single_intent'] and uv_ok[begin:stop+1].all():
            l=np.arange(max(begin,a-8),min(u,b)+1)
            rr=np.arange(u+1,min(m+2,stop))
            if len(l) and len(rr):
                gap3=np.linalg.norm(xyz[l,None]-xyz[rr],axis=2)
                gap2=np.linalg.norm(uv[l,None]-uv[rr],axis=2)
                choices=np.argwhere((gap3<=.012)&(gap2<=2))
                if len(choices):
                    ii,jj=max(choices,key=lambda x:(rr[x[1]]-l[x[0]],-gap3[tuple(x)]))
                    before,after=int(l[ii]),int(rr[jj])
                    # Use actual outbound/reapproach fragments. Traversals involving independently
                    # verified object contact or a distinct action remain unmodified above.
                    execution=uv[begin:stop+1]
                    intent=np.concatenate((uv[begin:before+1],uv[after:stop+1]))
                    matches.update(seam=[before,after],seam_gap_m=float(gap3[ii,jj]),seam_gap_px=float(gap2[ii,jj]),
                      execution_path=path_record(execution),intent_path=path_record(intent),
                      path_change_policy='near_coincident_splice_proposal_not_training_approved')
        chain.append(matches)
    return chain


def episode(row_id):
    r=CATALOG[row_id];src=r['source']; task=r['task']
    historical=ADMITTED[row_id]; known=EVENTS[row_id]
    phys_events={x['t'] for x in known if x['event'] in ('GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD','GOAL_COMPLETE_FREE')}
    sem_before=[]
    with h5py.File(r['path'],'r') as f:
        cam=read_episode(r,f)
        a,q=f['actions'][:],f['proprio'][:]
        assert np.isfinite(a).all() and np.isfinite(q).all()
        kpts=pad_positions(q)
        xyz=kpts.mean(1)
        uv,ok=project_expanded(xyz,*cam)
        _,kp=project_expanded(kpts,*cam); kp=kp.all(1)
        rot=Rotation.from_rotvec(q[:,3:6])
        width=median_filter(np.abs(q[:,6:]).sum(1),size=3,mode='nearest')
        n=len(a); sign=np.sign(a[:,6]).astype(int)
        raw=binary_runs(sign)
        proposals=[r for s,e,k in raw if k for r in [observable_response(width,s,e,k)] if r is not None]
        # Observe task media on every episode, at uniform landmarks and every response candidate.
        rgb=rgb_summary(f,[0,n//4,n//2,3*n//4,n,*[e['t'] for e in proposals],
                           *[e['command'] for e in proposals]])
        if src=='expert':
            archive=f['arm_xyz'][:]
            fk_error=float(np.max(np.linalg.norm(archive-xyz,axis=1)))
        else:
            fk_error=None
    local_rows=[]; ops=[]; tails=[]; possible_reverse=[]
    base_t={b['t']:b for b in BASE[row_id]}
    recovered_mask=np.zeros(n+1,bool)
    old_by_id={o['id']:o for o in historical}
    blind_map={}
    # Real future-mode event boundaries in the raw proposal pass come only from terminal
    # actuator response. Historical observations add a separately named optional guard.
    blind_cuts={p['t'] for p in proposals}
    mandatory=phys_events|blind_cuts
    held_history_possible=False
    def store(s,e,mode,origin,identity=None,ev=None,status=None,history=None):
        if s<0 or e>n or e<=s:return None
        ptype,text,exp=('UNKNOWN',None,'unverified_local_intent') if mode is None else ('PATH',None,'spatial_candidate')
        if history:
            ptype,text,exp=binding(history,task)
        project_ok=bool(ok[s:e+1].all())
        if not project_ok: ptype,text,exp='UNKNOWN',None,'invalid_dense_projection'
        info=dict(id=f'{row_id}:{origin}:{s}:{e}:{len(ops)}',source=src,row=row_id,task=task,episode=r['episode'],
             fork=r.get('fork_hash'),start=s,end=e,mode=mode,origin=origin,object=identity,expression=ptype,
             subtask=text,expression_reason=exp,boundary_event=ev,status=status,dense_path_valid=project_ok,
             held_or_detachment_certified=False)
        if e-s>=2 and project_ok:
            info['motion']=motion_descriptor(width,xyz,uv,rot,s,e)
            info['path_zero_after_projection']=bool(np.max(np.linalg.norm(uv[s:e+1]-uv[s],axis=1))<1e-9)
        ops.append(info)
        if project_ok and e-s>=16 and mode and origin!='historical':
            recovered_mask[s:e-15]|=kp[s:e-15]
        if ev and origin not in ('historical_preserved_window_only',):
            for vl in (4,8,12):
                t=e-vl
                if t>=s and project_ok and kp[t]:
                    tails.append(dict(op=info['id'],row=row_id,t=t,valid_length=vl,mode=mode,
                        origin=origin,terminal_observation=e,pool='isolated_no_runtime_release'))
        return info
    for i,phase in enumerate(raw):
        s,e,k=phase
        if not k:continue
        if k>0 and i>0:
            held_history_possible=True
        bounds=sorted({s,e,*[t for t in mandatory if s<t<e]})
        for lo,hi in zip(bounds[:-1],bounds[1:],strict=True):
            mode='MOVE_OPEN' if k<0 else 'MOVE_CLOSED'
            if hi-lo>=2:
                span=store(lo,hi,mode,'raw_sign_motion',status='provisional_actuator_motion_target_and_outcome_unverified')
                assert span is not None
                # Candidate reversible geometry only: prefer no active response nor interaction
                # in the same run; no guaranteed collision/hold claim from unprivileged records.
                if hi-lo>=32 and not any(lo<t<hi for t in phys_events):
                    m=span.get('motion',{})
                    if m.get('displacement_m',0)>=.02 and m.get('travel_px',0)>=2:
                        possible_reverse.append(dict(row=row_id,task=task,episode=r['episode'],source=src,start=lo,end=hi,
                             mode=mode,steps=hi-lo,proposal_type='empty_or_open_candidate' if k<0 else 'closed_hold_requires_confirmation',
                             selection='minimum_old_2cm_2px_for_pilot_coverage_only',state_restore='new_real_replay_required'))
            for L in LENS:
                start=np.arange(lo,max(lo,hi-L+1))
                end=start+L
                if not len(start):continue
                valid=(count_true(~ok,start,end+1)==0)&kp[start]
                start=start[valid]
                for x,y in bit_runs(np.isin(np.arange(lo,hi-L+1),start)):
                    local_rows.append((row_id,src,mode,L,lo+x,lo+y,'motion_candidate',None))
                    for k0 in range(lo+x,lo+y):
                        recovered_mask[k0:k0+L-15]|=kp[k0:k0+L-15]
    for p in proposals:
        k=next(j for j,(s,e,sg) in enumerate(raw) if s==p['command'])
        prev=raw[k-1] if k else None
        if not prev or prev[2]==0:continue
        t=p['t'];s,e=p['command'],p['command_end']
        first=prev[0]
        earlier=sorted(x for x in mandatory if first<x<s)
        # No full supervision across a different reliable interaction. The prior
        # confirmed grasp is a legitimate start of RELEASE transport.
        if earlier:first=max(earlier)
        if not any(first<x<t for x in phys_events if x!=t):
            oi=store(first,t,p['mode'],'raw_response_event',ev=p,status='unconfirmed_grip_event_hypothesis')
            if oi:
                for L in LENS:
                    t0=t-L
                    if t0>=first and t0<=s and ok[t0:t+1].all() and kp[t0]:
                        local_rows.append((row_id,src,p['mode'],L,t0,t0+1,'response_hypothesis',oi['id']))
    for o in historical:
        s,e=o['start'],o['end']
        mode,proof=independent_kind(sign,width,s,e,task)
        if o['operation']=='PICK' and mode not in ('GRASP',None):
            mode,proof=None,'already_closing_or_held_at_legacy_start_requires_visual_grasp_evidence'
        if o['operation']=='PLACE' and o['terminal']=='OPEN' and mode not in ('RELEASE',None):
            mode,proof=None,'opening_only_requires_prior_held_or_fixture_evidence'
        item=store(s,e,mode,'historical',o.get('object'),o.get('event'),'preserve_final_v11',history=o)
        item['independent_actuator_check']=proof
        item['goal_or_identity_source']='archive_labels_optional_reference'
        item['legacy_id']=o['id']
        item['prior_mode']=OLD_MODE.get(o['id'],{}).get('mode')
        item['quality']=o['quality']
        if item['mode']=='MOVE_OPEN' and o.get('object') is None and task in (1,2) and o['basis']=='verified_terminal_free_goal':
            item['expression']='UNKNOWN'
            item['expression_reason']='room_fixture_action_requires_RGB_or_reference_scope'
        blind_map[o['id']]=item
    orig_failed=[dict(row=row_id,source=src,id=o['id'],start=o['start'],end=o['end'],quality=o['quality'],
                       reason=o['basis'],details=o.get('reasons'),object=o.get('object')) for o in OLD[row_id]
                  if o['quality'] in ('failed_operation','unknown','verified_recovery')]
    retry=proposed_retry(r,sign,width,xyz,uv,proposals,known,historical,ok)
    for ret in retry:
        s,e=ret['start'],ret['end']
        if 'intent_path' in ret:
            ret['available_16step_windows']=[t for t in range(s,e-15) if kp[t] and ok[t:t+17].all()]
            ret['existing_baseline_windows']=sum(t in base_t for t in ret['available_16step_windows'])
        else:
            ret['available_16step_windows']=[]
    # No operation creation after data end; keep counts for shorter horizons in declared task intervals.
    short=Counter()
    for o in ops:
        if o['origin'] not in ('historical','raw_response_event'):continue
        for vl in range(1,min(o['end']-o['start']+1,16)):
            if vl not in (4,8,12):short[vl]+=1
    # Unique starts, not condition counts. Guard against an invalid projection
    # anywhere in the actual 16-transition window.
    starts=np.arange(max(0,n-15))
    ok_window=(count_true(~ok,starts,starts+17)==0)&kp[starts]
    local_inside=np.zeros(n+1,bool)
    artificial=set(); real_cross=set()
    for cut in mandatory:
        real_cross.update(range(max(0,cut-15),min(cut,len(starts))))
    for _,_,_,L,u,v,_,_ in local_rows:
        for x in range(u,v):
            local_inside[x:x+L-15]|=kp[x:x+L-15]
            if x+L not in mandatory:
                artificial.update(range(max(0,x+L-15), min(x+L,len(starts))))
    all_base=set(base_t)
    local_set=set(np.flatnonzero(local_inside[:len(starts)]&ok_window))
    raw_windows=set(np.flatnonzero(recovered_mask[:len(starts)]&ok_window))
    # Record exact legacy rows with only independent actuator compatibility evidence.
    base_audit=[(row_id,t,x['operation_id'],blind_map[x['operation_id']]['mode'],
                blind_map[x['operation_id']]['independent_actuator_check'],blind_map[x['operation_id']]['prior_mode'],
                int(t in local_set), int(t in real_cross), 'preserve_final_v11') for t,x in base_t.items()]
    summary=dict(source=src,row=row_id,task=task,episode=r['episode'],frames=n+1,actions=n,
           complete_possible=len(starts),projectable_possible=int(ok_window.sum()),fk_max_m=fk_error,
           full_existing=len(base_t),raw_window_unique=len(raw_windows),local_window_unique=len(local_set),
           raw_window_new=len(raw_windows-all_base),local_window_new=len(local_set-all_base),
           artificial_candidates=len(artificial-real_cross),artificial_covered_existing=len((artificial-real_cross)&all_base),
           artificial_covered_local=len((artificial-real_cross)&local_set),
           real_crossing_candidates=len(real_cross),real_crossing_raw_unadmitted=len(real_cross-raw_windows),
           unsupported_short_starts=dict(short))
    return dict(summary=summary,ops=ops,tails=tails,segments=local_rows,events=proposals,media=rgb,
                retry=retry,reverse=possible_reverse,failures=orig_failed,base_audit=base_audit)


SCHEMA="""
CREATE TABLE episode(id INTEGER PRIMARY KEY, source TEXT, task INT, episode INT, record TEXT);
CREATE TABLE operation(id TEXT PRIMARY KEY, rowid INT, source TEXT, mode TEXT, origin TEXT, expression TEXT,
                       s INT, e INT, record TEXT);
CREATE INDEX operation_epoch ON operation(rowid,origin,s,e);
CREATE TABLE local_start_span(rowid INT, source TEXT, mode TEXT, steps INT, u INT, v INT, scope TEXT, parent TEXT);
CREATE INDEX local_epoch ON local_start_span(rowid,scope,steps);
CREATE TABLE historical_window(rowid INT,t INT,original_op TEXT,actuator_candidate TEXT,actuator_evidence TEXT,
                          previous_strict_mode TEXT,additional_local_option INT,sees_observed_boundary INT,disposition TEXT,
                          PRIMARY KEY(rowid,t));
"""


def run(out,workers):
    cfg,release=startup()
    sidekeys=('summary','tails','events','media','retry','reverse','failures')
    outputs={}
    sql_path=out/'portable_index.sqlite'
    with sqlite3.connect(sql_path) as con:
        con.executescript(SCHEMA)
        for key in sidekeys:outputs[key]=gzip.open(out/f'{key}.jsonl.gz','wt',compresslevel=3)
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for k, result in enumerate(pool.map(episode,sorted(CATALOG),chunksize=8),1):
                    a=result['summary']; rid=a['row'];row=CATALOG[rid]
                    con.execute('INSERT INTO episode VALUES(?,?,?,?,?)',(rid,row['source'],row['task'],row['episode'],
                                json.dumps({k:v for k,v in row.items() if k!='windows'},separators=(',',':'))))
                    con.executemany('INSERT INTO operation VALUES(?,?,?,?,?,?,?,?,?)',
                          ((o['id'],rid,o['source'],o['mode'],o['origin'],o['expression'],o['start'],o['end'],
                            json.dumps(o,separators=(',',':'))) for o in result['ops']))
                    con.executemany('INSERT INTO local_start_span VALUES(?,?,?,?,?,?,?,?)',result['segments'])
                    con.executemany('INSERT INTO historical_window VALUES(?,?,?,?,?,?,?,?,?)',result['base_audit'])
                    for f in sidekeys:
                        outputs[f].write(json.dumps(dict(row=rid,source=row['source'],data=result[f]),separators=(',',':'))+'\n')
                    if k%250==0:con.commit()
            con.commit()
            assert con.execute('PRAGMA integrity_check').fetchone()==('ok',)
            assert con.execute('SELECT count(*) FROM historical_window').fetchone()==(142791,)
        finally:
            for f in outputs.values():f.close()
    manifest=dict(version='v21-portable-data-audit-candidate',scope='Train-only',database=str(sql_path),
            final_v11_manifest=cfg['event_release'],final_v11_sha256=cfg['event_release_sha256'],
            episode_index=str(cfg['episode_index']),task_text={k:dict(language=v[0],source=v[1]) for k,v in LANG.items()},
            candidate_only=True,model_changed=False,training_authorized=False,
            coordinate_contract=dict(grid=[128,128],normalization=127,extent=[-32,159],samples=32),
            dedup_key=['source','task','episode','t','length'],condition_key=['physical_key','operation_bounds','mode','object','intent_type','variant'],
            local_span='u inclusive, v exclusive; each indexed local operation extends from u to u+steps. Anchor FK and dense path checked. Verify each interior t geometry.',
            evidence='Observed action, proprio and sparse RGB independent. Final v1.1 annotations and boundary guards are auxiliary. Hypotheses are not admissions.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=14)
    a=p.parse_args();run(a.out,a.workers)
