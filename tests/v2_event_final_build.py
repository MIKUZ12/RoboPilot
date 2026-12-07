"""Build versioned Train candidates from complete, authorized Canonical episodes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from idm_book_sim import local_model

from v2_canonical_resync import digest
from v2_event_data import ADMIT, BITS, PRIORITY, blocks, identify, movement, segment, window_tags, start_fingerprint
from v2_event_final_paths import augment, geometry, norm, protect, sanitize, tokens
from v2_expert_cf_audit import obstacles
from wan_v2_event_contract import LENGTHS, RESYNC_OBSERVATION, condition_path, project_expanded
from wan_v2_train_geometry import INDEX, pad_positions


ROOT=INDEX.parents[1]
RESYNC=ROOT/'v2-canonical-resync-3BqIvZAD'
PHASE1=ROOT/'v2-event-phase1-A7XBkIfD'
VERSION='V2-Event Phase 1 Final v1'
HORIZONS=(4,8,12,16)
MOTION_KEYS=('net_m','arc_m','directness','reversals','reverse_fraction','speed_jump_m',
             'attitude_change_rad','attitude_peak_rad')


def lines(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f:
        yield from map(json.loads,f)


def dump(file,row):
    file.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def sources(out):
    manifest=json.loads((RESYNC/'manifest.json').read_text())
    for name in ('expert_sources.jsonl','expert_native.jsonl','full16_candidate_index.jsonl.gz'):
        assert digest(RESYNC/name)==manifest['outputs'][name],name
    assert digest(INDEX)==manifest['historical_train_sha256']
    old=json.loads(INDEX.read_text())
    train=json.loads(Path(old['legal_split']).read_text())['splits']['train']
    contexts=set(train['contexts']) if 'contexts' in train else None
    experts=list(lines(RESYNC/'expert_sources.jsonl'))
    assert len(experts)==442 and {(r['task'],r['episode']) for r in experts}=={tuple(x) for x in train['experts']}
    cf=[r | {'row':i} for i,r in enumerate(old['records']) if r['source']=='cf']
    assert len(cf)==3399
    if contexts is not None:
        assert all(r['context'] in contexts for r in cf)
    assert len({r['row'] for r in experts+cf})==3841
    expert_native={(r['task'],r['episode']):r for r in lines(RESYNC/'expert_native.jsonl')}
    cf_file=out/'cf_native_seeded.jsonl'
    cf_native={(r['task'],r['episode']):r for r in lines(
        cf_file if cf_file.is_file() else PHASE1/'cf_native_goal_verification.jsonl')}
    if cf_file.is_file():
        assert len(cf_native)==3399
    for r in experts+cf:
        yield r, (expert_native if r['source']=='expert' else cf_native).get((r['task'],r['episode']))


def annotate(actions,q,arm,xyz,held,touch,names,native):
    physical=identify(actions,q,arm,xyz,held,touch,names,native)
    commands=np.sign(actions[:,6])
    command_starts=np.r_[0,np.flatnonzero(np.diff(commands))+1]
    new=[]
    for c in command_starts:
        if commands[c] and (c or not (commands[c]>0 and held[0].any())):
            new.append(dict(event='CLOSE_START' if commands[c]>0 else 'OPEN_START',t=int(c),
                            object=None,command=int(c),observation_index=True,
                            command_already_active_unknown=bool(c==0)))
    for ev in physical:
        if ev['event'] in {'FAILED_GRASP','UNVERIFIED_GRASP'}:
            new.append(dict(event='RESET_OPEN_COMPLETE',t=ev['t'],object=ev['object'],
                            command=ev['open_command'],evidence=ev['evidence'],
                            confirmed_failed_grasp=ev['event']=='FAILED_GRASP'))
    events=sorted(physical+new,key=lambda e:(e['t'],e['event']))
    return physical,events


def intentions(physical, actions, held, touch, xyz, arm, names, r):
    # Legacy segmentation uses confirmed reopen as the clean-pick boundary.
    spans=segment(physical,actions,held,touch,xyz,arm,names,r.get('object_name'),r['source'])
    failures={e['t']:e for e in physical if e['event'] in {'FAILED_GRASP','UNVERIFIED_GRASP'}}
    result=[]
    for o in spans:
        s,e=o['start'],o['end']
        ev=o.get('event') or {}
        if o.get('auxiliary'):
            failure=failures.get(s)
            if (failure and failure['event']=='FAILED_GRASP' and failure['object'] is not None
                    and failure['object']==o['object']):
                start=failure['open_command']
                result.append(o | dict(start=start,basis='verified_same_object_reset_and_regrasp',
                                       failed_grasp_confirmation=s, reset_command=start))
            continue
        if ev.get('event') in {'FAILED_GRASP','UNVERIFIED_GRASP'}:
            cut=ev['open_command']
            if s<cut:
                result.append(o | dict(end=cut,terminal='CLOSE',basis=ev['event'],
                                       event_boundary='open_command_after_failed_attempt'))
            if cut<e:
                reset=ev | dict(event='RESET_OPEN_COMPLETE',command=cut,confirmed_failed_grasp=ev['event']=='FAILED_GRASP')
                result.append(o | dict(start=cut,operation='RESET',terminal='OPEN',event=reset,
                                       quality='verified_recovery' if ev['event']=='FAILED_GRASP' else 'unknown',
                                       basis='physical_reopen_after_attempt',
                                       isolated_reset=True,event_boundary='confirmed_actual_open'))
        else:
            result.append(o)
    base=[o for o in result if not o.get('auxiliary')]
    assert base[0]['start']==0 and base[-1]['end']==len(actions)
    assert all(a['end']==b['start'] for a,b in zip(base,base[1:]))
    return result


def read_episode(r,f):
    n=r['frames']; meta=json.loads(f.attrs['provenance'])
    assert all(meta[k]==r[k] for k in ('task','episode','source'))
    assert f['actions'].shape==(n-1,7) and len(f['proprio'])==n
    assert all(f[name].shape==(n,128,128,3) and f[name].dtype==np.uint8
               for name in ('agentview_rgb','eye_in_hand_rgb'))
    assert np.array_equal(f['frame_index'][:],np.arange(n))
    dt=np.diff(f['timestamp'][:])
    assert np.allclose(dt,.05,rtol=0,atol=2e-6),(r['row'],dt.min(),dt.max())
    if r['source']=='expert':
        assert meta['observation_contract']==RESYNC_OBSERVATION and f['frame_ok'][:].all()
        assert np.array_equal(f['archive_state_index'][:],np.arange(1,n+1))
        assert np.array_equal(f['archive_action_index'][:],np.arange(1,n))
    else:
        assert n==129 and meta['fork_hash']==r['fork_hash'] and meta['context']['context_id']==r['context']
    assert np.allclose(f['camera_position'][:,0],f['camera_position'][0,0],atol=1e-9)
    assert np.allclose(f['camera_rotation'][:,0],f['camera_rotation'][0,0],atol=1e-9)
    return f['camera_position'][0,0],f['camera_rotation'][0,0],f['camera_fovy'][0]


@lru_cache(maxsize=24)
def archived_geom_owners(xml):
    model=mujoco.MjModel.from_xml_string(local_model(xml))
    return tuple(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(k)) or '' for k in model.geom_bodyid)


def expert_obstacles(row, f, names):
    # HDF5's XML attribute is only a geom-ID dictionary. Contact samples come exclusively from Resync.
    from hashlib import sha256
    with h5py.File(row['raw'],'r') as raw:
        xml=raw[f"data/demo_{row['episode']}"].attrs['model_file']
    assert sha256(xml.encode()).hexdigest()==row['raw_xml_sha256']
    owners=archived_geom_owners(xml)
    hand=np.asarray(['gripper0' in x for x in owners])
    arm=np.asarray(['robot0_link' in x and 'robot0_link0' not in x for x in owners])
    obj=np.asarray([any(x==n or x.startswith(n+'_') for n in names) for x in owners])
    robot=np.asarray([x.startswith(('gripper0','robot0')) for x in owners])
    other=~(robot|obj)
    pairs=f['contact_geom_pairs'][:]
    offsets=f['contact_offsets'][:]
    assert offsets[-1]==len(pairs) and (not len(pairs) or pairs.max()<len(owners))
    a,b=pairs.T
    bad=lambda i,j: (arm[i] & ~robot[j]) | (hand[i] & other[j])
    flags=bad(a,b)|bad(b,a)
    return np.array([flags[i:j].any() for i,j in zip(offsets[:-1],offsets[1:],strict=True)]),None


def path_record(o, uv, arm, obj, hold, touch, q, act, events):
    s,e=o['start'],o['end']
    near=norm(obj-arm) if obj is not None else np.full(len(arm),np.inf)
    critical,limits=protect(uv,arm,act,near,events,s,e,o['operation'],hold)
    retry=o['quality']=='verified_recovery' or o['basis'] in {'FAILED_GRASP','UNVERIFIED_GRASP'}
    audit, options,=geometry(uv,arm,hold,touch,np.abs(q[:,6:]).sum(axis=-1),critical,retry)
    permit=not audit['ambiguous_path'] and o['quality'] in ADMIT
    clean={}
    comparisons={}
    for eps in (1,2,3,4):
        dense, change=sanitize(uv,options if permit else (),critical,eps)
        pts=tokens(dense)
        raw_pts=tokens(uv)['uv'] if change['intervals'] else None
        if (raw_pts is not None and (norm(np.asarray(raw_pts)-pts['uv']).max()>eps+1e-5
                or not np.array_equal(dense[[0,-1]],uv[[0,-1]]))):
            change.update(intervals=[],peak_px=0.,removed_crossings=0,removed_folds=0,
                          rejected=change['rejected'] | {'resampled_ordered_displacement':1})
            dense=uv
            pts=tokens(uv)
        comparisons[str(eps)]=change
        if change['intervals']:
            clean[str(eps)]=dict(dense=dense.tolist(),**pts)
    # Use only the smallest passing change for the augmentation bank. All settings remain selectable.
    proposed=next(iter(clean),None)
    base=uv if proposed is None else np.asarray(clean[proposed]['dense'])
    limit_frames=limits.copy()
    for l,h in comparisons.get(proposed,{}).get('intervals',[]):
        limit_frames[l:h+1]=0
    base_feat=condition_path(base)
    aug, scores={},{}
    for amp in (1,3,6):
        if o['quality'] not in (*ADMIT,'verified_recovery'):
            break
        if o['source']=='cf' and s==0:
            scores[str(amp)]=dict(status='fallback',reason='preserve_raw_fork_anchor',peak_px=0.,model_peak_px=0.)
            continue
        x,p,score=augment(base,limit_frames,[173,o['row'],s,e,amp],amp,base_feat)
        score.update(endpoint_error_px=float(norm(x[[0,-1]]-base[[0,-1]]).max()),
                     protected_error_px=float(norm(x[critical]-base[critical]).max()),
                     outside_expansion=0,new_intersections=0)
        scores[str(amp)]=score
        if score['status']!='fallback':
            augmented_uv=p[:,:2]*127
            augmented_uv[[0,-1]]=base[[0,-1]]
            aug[str(amp)]=dict(dense=x.tolist(),uv=augmented_uv.tolist(),
                               features=condition_path(augmented_uv,spatial_samples=True).tolist(),**score)
    return dict(raw_dense=uv.tolist(),raw=tokens(uv),audit=audit,protected_frames=(np.flatnonzero(critical)+s).tolist(),
                cleanup=comparisons,clean=clean,recommended_candidate_px=proposed,augmentation=aug,augmentation_audit=scores)


def frame_flags(t,j,op,events,held,touch,q,xyz,arm,actions):
    present=bool(held[t,j]) if j is not None else False
    prev=actions[t-1,6] if t else actions[0,6]
    name=op['object']
    width=np.abs(q[t,6:]).sum()
    active=next((x for x in reversed(events) if x['t']<=t and x['object']==name and
                 x['event'] in {'GRASP_COMPLETE','RELEASE_COMPLETE','DROP'}),None) if name else None
    low=bool(present and active and active['event']=='GRASP_COMPLETE' and xyz[t,j,2]-active['object_height_at_hold_m']<.02)
    closing_pending=bool(j is not None and prev>0 and width<=.077 and not present and
                         norm(xyz[t,j]-arm[t])<=.06)
    release=next((x for x in events if x['event']=='RELEASE_COMPLETE' and x['object']==name
                  and x['command']<t<x['t']),None) if name else None
    opening_pending=bool(release and prev<0 and width-np.abs(q[release['command'],6:]).sum()>=.002
                         and (present or touch[t,j]))
    handoff=bool(op['after_release'] and t-op['start']<=8 and not held[t].any())
    return [int(x) for x in (present,low,closing_pending,opening_pending,handoff)]


def verify_held_interval(s,stop,j,held,touch,q,xyz,arm,action,allow_bridge):
    if j is None or stop<s:
        return False,[]
    raw=held[s:stop+1,j]
    if raw.all():
        return True,[]
    if not allow_bridge:
        return False,[]
    width=np.abs(q[:,6:]).sum(axis=-1)
    relative=xyz[:,j]-arm
    accepted=[]
    for a,b in blocks(~raw):
        i,j_next=s+a,s+b
        # This is a continuity review, not a synthetic held label or a modification to grasp/release.
        if (b-a>2 or i==s or j_next>stop or not touch[i:j_next,j].all()
                or not (action[i-1:j_next,6]>0).all()
                or np.max(width[i-1:j_next+1])>.077
                or np.ptp(width[i-1:j_next+1])>=.002
                or max(norm(relative[i:j_next]-relative[i-1]).max(),
                       norm(relative[i:j_next]-relative[j_next]).max())>.012):
            return False,[]
        accepted.extend(range(i,j_next))
    return True,accepted


def process(job):
    r,native=job
    assert digest(r['path'])==r['sha256'],r['row']
    with h5py.File(r['path'],'r') as f:
        cam=read_episode(r,f)
        q,a,arm,xyz,held,touch=(f[k][:] for k in ('proprio','actions','arm_xyz','objects','held','touched'))
        assert held.dtype==touch.dtype==np.bool_
        names=f['names'].asstr()[:].tolist()
        assert np.isfinite(q).all() and np.isfinite(xyz).all() and np.isfinite(a).all()
        unsafe,contact_error=obstacles(r['path'],f,names) if r['source']=='cf' else expert_obstacles(r,f,names)
        fingerprint=start_fingerprint(f) if r['source']=='cf' else None
        uv,valid=project_expanded(arm,*cam)
        if r['source']=='expert':
            assert np.max(norm(uv-f['arm_uv'][:]))<.001
            assert np.max(norm(arm-f['finger_pad_xyz'][:].mean(axis=1)))<1e-6
    _, keypoints_ok=project_expanded(pad_positions(q),*cam)
    physical,events=annotate(a,q,arm,xyz,held,touch,names,native)
    # Internal protection includes the confirmed state and the original OPEN/CLOSE command.
    spans=intentions(physical,a,held,touch,xyz,arm,names,r)
    orient=Rotation.from_rotvec(q[:,3:6])
    rot=(orient[:-1].inv()*orient[1:]).magnitude()
    windows=[]
    for i,o in enumerate(spans):
        s,e=o['start'],o['end']
        j=names.index(o['object']) if o['object'] in names else None
        op_id=f"{r['row']}:{i}"
        selected=np.zeros(len(q),bool) if j is None else held[:,j]
        observed=bool(unsafe[s:e+1].any()) if unsafe is not None else None
        o.update(row=r['row'],source=r['source'],task=r['task'],episode=r['episode'],id=op_id,
                 context=r.get('context'),fork_hash=r.get('fork_hash'),steps=e-s,obstacle_contact_20hz=observed,
                 collision_or_force='unknown',motion=movement(arm[s:e+1],rot[s:e]),
                 coordinate_contract='v2-event-expanded',motion_stratum='held' if selected[s] else 'free',
                 path_valid=bool(valid[s:e+1].all()))
        disabled=None
        orig=o['quality']
        if o['quality'] in (*ADMIT,'verified_recovery'):
            if r['source']=='cf' and observed is not False:
                disabled='non_task_boundary_contact_review' if observed else 'contact_evidence_missing'
            elif (np.abs(a[s:e,6])<1e-6).any() or np.count_nonzero(np.diff(np.sign(a[s:e,6])))>1:
                disabled='ambiguous_or_repeated_grip'
            elif o['operation']=='PLACE':
                before_open=(o.get('event') or {}).get('command')
                stop=e if before_open is None else before_open
                reliable,bridged=verify_held_interval(s,stop,j,held,touch,q,xyz,arm,a,r['source']=='expert')
                o['held_continuity_evidence']='bracketed_contact_and_comotion' if bridged else 'strict_bilateral' if reliable else 'unknown'
                o['held_continuity_bridged_frames']=bridged
                if not reliable:
                    disabled='held_continuity_unverified'
            if disabled:
                o.update(quality='unknown',quality_before_screen=orig)
        reasons=[]
        if disabled: reasons.append(disabled)
        if o['quality'] not in (*ADMIT,'verified_recovery'):
            reasons.append(o['basis'])
        if e-s<4: reasons.append('fewer_than_4_transitions')
        if o['terminal'] is None: reasons.append('unknown_terminal_grip')
        if not o['path_valid']:
            reasons.append('beyond_32px' if np.isfinite(uv[s:e+1]).all() else 'invalid_projection_depth')
        o['reasons']=reasons
        o['path']=None
        if np.isfinite(uv[s:e+1]).all():
            if o['path_valid']:
                p=path_record(o,uv[s:e+1],arm[s:e+1],None if j is None else xyz[s:e+1,j],
                              selected[s:e+1],touch[s:e+1].any(-1),q[s:e+1],a[s:e],events)
                o['path_record']=p
                o['path']=p['raw']['uv']
            else:
                o['path_record']={'raw_dense':uv[s:e+1].tolist(),'audit':{'reason':'beyond_32px'}}
        o['full_windows']=[];o['tail_candidates']={str(k):[] for k in HORIZONS[:-1]}
        if r['source']=='cf' and s==0:
            o['initial_fingerprint']=fingerprint
            o['prefix_xyz']=arm[:17].tolist()
            o['prefix_uv']=uv[:17].tolist() if np.isfinite(uv[:17]).all() else None
        for t in range(s,e):
            length=min(16,e-t)
            end=t+length
            state,future=window_tags(o,t,end,arm,xyz,held,touch,names,a,physical)
            bucket=next((tag for tag in PRIORITY if tag in state or tag in future),'Other')
            ss,ff=[sum(BITS[x] for x in tags) for tags in (state,future)]
            w_reasons=reasons.copy()
            if length not in LENGTHS:
                w_reasons.append('unsupported_tail_length')
            elif length<16:
                stop_event=o.get('event') or {}
                if stop_event.get('t')!=e or stop_event.get('event') not in {
                    'GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD','GOAL_COMPLETE_FREE','RESET_OPEN_COMPLETE'
                }:
                    w_reasons.append('no_verified_completion_event_at_tail_end')
            if not keypoints_ok[t].all():
                w_reasons.append('current_geometry_outside_expansion_or_invalid')
            flags=frame_flags(t,j,o,events,held,touch,q,xyz,arm,a)
            if not w_reasons:
                if length==16:
                    o['full_windows'].append([t,bucket,ss,ff])
                else:
                    o['tail_candidates'][str(length)].append([t,bucket,ss,ff])
            stats=movement(arm[t:end+1],rot[t:end]) if r['source']=='cf' or not w_reasons else {}
            windows.append([f'{op_id}:{t}:{length}',op_id,r['source'],r['task'],r['episode'],r['row'],
                            t,length,o['quality'],o['object'],o['operation'],o['terminal'],bucket,ss,ff,
                            ';'.join(w_reasons),*flags,*[stats.get(k) for k in MOTION_KEYS]])
        if not o['path_valid'] and 'path_record' not in o:
            o['path_record']={'raw_dense':[[float(x) if np.isfinite(x) else None for x in y] for y in uv[s:e+1]],
                              'audit':{'reason':'invalid_projection_depth'}}
    return r,events,spans,windows,contact_error


WINDOW_HEADER=('window_id','operation_id','source','task','episode','row','t','valid_length','quality','object','operation',
               'terminal','bucket','start_mask','future_mask','reasons','held_start','low_held_start',
               'closed_unstable_start','open_not_detached_start','handoff_start',*MOTION_KEYS)


def main(out,workers):
    jobs=list(sources(out))
    print('authorized episodes',Counter(x[0]['source'] for x in jobs),flush=True)
    with (out/'episodes.jsonl').open('w') as ep, (out/'operations.jsonl').open('w') as ops, \
         gzip.open(out/'windows.csv.gz','wt',newline='') as wf, (out/'paths.jsonl.gz.tmp').open('wb') as raw:
        writer=csv.writer(wf);writer.writerow(WINDOW_HEADER)
        with gzip.open(raw,'wt',compresslevel=3) as pf, ProcessPoolExecutor(max_workers=workers) as pool:
            for k,(r,events,spans,windows,contact_error) in enumerate(pool.map(process,jobs,chunksize=2),1):
                dump(ep,r | {'events':events,'contact_error':contact_error})
                for o in spans:
                    if 'path_record' in o:
                        dump(pf,{'operation_id':o['id']} | o.pop('path_record'))
                    dump(ops,o)
                writer.writerows(windows)
                if k%250==0:
                    print('episodes processed',k,flush=True)
    (out/'paths.jsonl.gz.tmp').rename(out/'paths.jsonl.gz')
    (out/'build_complete.json').write_text(json.dumps({'version':VERSION,'episodes':len(jobs)})+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--workers',type=int,default=8)
    a=cli.parse_args()
    main(a.out,a.workers)
