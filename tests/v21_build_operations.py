"""Train-only V2.1 data builder. SQLite indexes ranges without expanding overlap."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sqlite3

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from v2_event_final_build import read_episode, verify_held_interval
from v21_pre_audit_motion import CATALOG, V1, contacts, count_true, curve_data, digest, lines
from wan_robomaster_v0_data import split
from wan_v2_event_contract import project_expanded, condition_path
from wan_v2_train_geometry import pad_positions

ROOT = Path('/ML-vePFS/novel_rd/jesse/experiments/v2-event-ab-10k-AjwjfPHI/Exp_A')
MODE = {'MOVE_OPEN':0, 'GRASP':1, 'MOVE_CLOSED':2, 'RELEASE':3}
VERSION = {'expert':'canonical-resync-expert-v1', 'cf':'canonical-verified-cf-v1'}
LENS = (16,32,48,64)
OLD, BASE, EVENTS, ADMITTED, DISPOSITION, GOALS = (defaultdict(list) for _ in range(6))


def settings():
    cfg = json.loads((ROOT/'candidate_config.json').read_text())
    release = Path(cfg['event_release'])
    assert digest(release/'manifest.json') == cfg['event_release_sha256']
    spec = json.loads((release/'manifest.json').read_text())
    train = split('train')
    experts, cfs, contexts = set(map(tuple, train['experts'])), set(train['samples']), set(train['contexts'])
    for r in lines(Path(cfg['episode_index'])):
        assert r['source'] in VERSION
        if r['source']=='expert':
            assert (r['task'],r['episode']) in experts
        else:
            assert r['episode'] in cfs and r['context'] in contexts
        CATALOG[r['row']] = {k:v for k,v in r.items() if k!='windows'}
    assert Counter(r['source'] for r in CATALOG.values()) == {'expert':442, 'cf':3399}
    for o in lines(V1/'operations.jsonl'):
        assert o['row'] in CATALOG
        OLD[o['row']].append({k:o.get(k) for k in ('id','row','start','end','object','operation','terminal','quality','basis','reasons','event','path')})
    for r in lines(V1/'episodes.jsonl'):
        assert r['row'] in CATALOG
        EVENTS[r['row']] = r['events']
    for src, n in (('expert',76364),('cf',66427)):
        file = release/f'{src}_16_index.jsonl.gz'
        assert digest(file)==spec['files'][file.name]
        use = list(lines(file))
        assert len(use)==n and len({(w['row'],w['t']) for w in use})==n
        for w in use:
            BASE[w['row']].append(w)
    expert_ops = list(lines(release/'expert_operations_raw.jsonl.gz'))
    for o in expert_ops:
        ADMITTED[o['row']].append({k:v for k,v in o.items() if k!='raw_dense'})
    for rid, spans in OLD.items():
        ids = {w['operation_id'] for w in BASE[rid]}
        if CATALOG[rid]['source']=='cf':
            ADMITTED[rid] = [o for o in spans if o['id'] in ids]
        assert ids <= {o['id'] for o in ADMITTED[rid]}
    with (release/'window_7074_disposition.csv').open(encoding='utf-8-sig') as f:
        for d in csv.DictReader(f):
            if 'row' in d and 't' in d:
                DISPOSITION[int(d['row'])].append(d)
    from v2_event_final_build import RESYNC
    for r in lines(RESYNC/'expert_native.jsonl'):
        assert (r['task'],r['episode']) in experts
        GOALS[r['task'],r['episode']] = r['goals']
    return cfg, release


def spans(mask):
    ix = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(ix[::2],ix[1::2],strict=True))


def motion_metrics(q, xyz, uv, curve, s, e, event_set):
    a, ap, turns, rr, vel, spatial = curve
    delta = xyz[e]-xyz[s]
    i = int(np.argmax(np.abs(delta)))
    d = float(np.linalg.norm(delta))
    ww = len(q)-1
    start = min(s,ww-1); end = e-1
    lm = float(np.median(vel[s:e]))
    tail = vel[max(s,e-5):e]
    angle = np.linalg.norm(rr,axis=1)*20
    slope = float(np.polyfit(np.arange(len(tail)),tail,1)[0])
    post = vel[e:min(ww,e+5)].tolist()
    return dict(direction=('XYZ'[i]+('+' if delta[i]>=0 else '-')) if d>=.01 else 'near_stationary',
                net_m=d, arc_m=float(a[e]-a[s]), net_px=float(np.linalg.norm(uv[e]-uv[s])),
                arc_px=float(ap[e]-ap[s]), max_turn_deg=float(np.rad2deg(max(turns[s+1:e],default=0))),
                curvature_rad_m=float(spatial[s+1:e].sum()/max(a[e]-a[s],1e-9)),
                start_velocity_m_s=float(vel[start]), end_velocity_m_s=float(vel[end]),
                start_angular_rad_s=float(angle[start]), end_angular_rad_s=float(angle[end]),
                terminal_linear_m_s_last5=tail.tolist(),
                terminal_angular_rad_s_last5=angle[max(s,e-5):e].tolist(),
                terminal_speed_slope_m_s_per_step=slope,
                end_to_median_speed_ratio=float(vel[end]/lm) if lm else None,
                post_end_speed_m_s_first5=post,
                endpoint_event=sorted(event_set.get(e,[])))


def process(rid):
    r = CATALOG[rid]
    src = r['source']
    with h5py.File(r['path']) as f:
        cam = read_episode(r,f)
        q,a,xyz,objects,held,touch = (f[k][:] for k in ('proprio','actions','arm_xyz','objects','held','touched'))
        names = f['names'].asstr()[:].tolist()
        collision = contacts(r,f,names)
        goals = f['goal_predicates'][:] if src=='expert' else None
        if src=='expert':
            assert np.max(np.linalg.norm(f['finger_pad_xyz'][:].mean(1)-xyz,axis=1))<1e-6
    n = len(a)
    uv, ok = project_expanded(xyz,*cam)
    _, kok = project_expanded(pad_positions(q),*cam)
    kp = kok.all(1)
    valid = np.isfinite(a).all(1)&(np.abs(a)<=1.00001).all(1)
    opn, cls = (a[:,6]<0)&valid,(a[:,6]>0)&valid
    unknown = collision is None
    contact = np.ones((n+1,2+len(names)),bool) if unknown else collision
    free = ~(held|touch).any(1)&~contact[:,1]
    width = np.abs(q[:,6:]).sum(1)
    kept = held&(held.sum(1)==1)[:,None]&(width<=.077)[:,None]&~(touch&~held).any(1)[:,None]&~contact[:,0,None]
    airborne = kept&~contact[:,2:]
    relative = (objects-xyz[:,None])@Rotation.from_rotvec(q[:,3:6]).as_matrix()
    ev = EVENTS[rid]
    event_at = defaultdict(set)
    for item in ev:
        event_at[item['t']].add(item['event'])
    curve = curve_data(xyz,uv,q)
    base = {w['t']:w for w in BASE[rid]}
    admitted = ADMITTED[rid]
    old = OLD[rid]
    oldids = {o['id']:o for o in old}
    backups = {int(x['t']):x for x in DISPOSITION[rid]}
    ops, compat, kept_tails, handoff, trace = [], [], [], [], []
    counts = Counter()
    fail = np.zeros(n,bool)
    unresolved = np.zeros(n,bool)
    for o in old:
        reason = ' '.join(o.get('reasons') or [])+' '+o['basis']
        if o['quality'] in ('failed_operation','verified_recovery'):
            fail[o['start']:o['end']] = True
        elif any(k in reason for k in ('unverified','untrusted','unknown','mismatch','invalid_projection')):
            unresolved[o['start']:o['end']] = True
    allowed = np.zeros(n,bool)
    for o in admitted:
        allowed[o['start']:o['end']] = True
    unresolved &= ~allowed
    strict_interaction = defaultdict(set)

    def decline(s,e,reason):
        counts[reason]+=1
        return reason

    def mode_motion(s,e,mode,j):
        if unknown or not ok[s:e+1].all() or not valid[s:e].all():
            return 'invalid_coordinates_actions_or_contact'
        if mode=='MOVE_OPEN':
            if not (opn[s:e].all() and free[s:e+1].all()):
                return 'not_open_empty_contact_clear'
        else:
            if j is None or not (cls[s:e].all() and airborne[s:e+1,j].all()):
                return 'hold_interrupted_or_external_support'
            if np.linalg.norm(relative[s:e+1,j]-relative[s,j],axis=1).max()>.02:
                return 'object_relative_drift'
        return None

    def event_op(s,e,mode,j,item,legacy=None):
        if unknown or not ok[s:e+1].all() or not valid[s:e].all() or j is None:
            return 'invalid_coordinates_actions_contact_or_object'
        name=names[j]
        if not item or item.get('object')!=name or item.get('t')!=e:
            return 'no_matching_confirmation'
        c=item.get('command')
        if c is None or not s<=c<e:
            return 'confirmed_transition_not_wholly_inside'
        if contact[s:e+1,0].any() or (touch[s:e+1].sum(1)>touch[s:e+1,j]).any():
            return 'other_contact'
        if mode=='GRASP':
            if item['event']!='GRASP_COMPLETE' or held[s].any() or not held[e-2:e+1,j].all():
                return 'not_confirmed_grasp'
            if not (opn[s:c].all() and cls[c:e].all()):
                return 'earlier_attempt_or_reopen'
        else:
            if item['event']!='RELEASE_COMPLETE' or not held[s,j] or not (~held[e-2:e+1,j]&~touch[e-2:e+1,j]).all():
                return 'not_confirmed_release'
            verified,_ = verify_held_interval(s,c,j,held,touch,q,objects,xyz,a,src=='expert')
            if not (verified and cls[s:c].all() and opn[c:e].all()):
                return 'release_continuity_unverified'
            support = legacy and legacy.get('prescription_review')
            goalids = [i for i,g in enumerate(GOALS.get((r['task'],r['episode']),[]))
                       if len(g)>2 and g[1]==name and g[0] in ('on','in')]
            verified_goal = (item.get('goal_verified') is True if goals is None
                             else bool(goalids and goals[e,goalids].all()))
            if not (verified_goal or support and legacy['terminal']=='OPEN'):
                return 'local_target_goal_unverified'
        return None

    def make(s,e,mode,j,pool,idx,legacy=None):
        name=names[j] if j is not None else None
        oid=f'{rid}:{pool}:{idx}'
        goal = next((o.get('event') for o in admitted if o['end']==e and o['object']==name
                     and (o.get('event') or {}).get('event','').startswith('GOAL_COMPLETE')),None)
        item=dict(id=oid,row=rid,pool=pool,start=s,end=e,mode=mode,mode_valid=mode is not None,
                  object=name,terminal=('OPEN' if mode in ('MOVE_OPEN','RELEASE') else 'CLOSE') if mode else legacy['terminal'],
                  source=src,task=r['task'],episode=r['episode'],context=r.get('context'),fork_hash=r.get('fork_hash'),
                  event=goal,legacy_id=legacy['id'] if legacy else None)
        path=(legacy['path'] if legacy else (condition_path(uv[s:e+1])[:,:2]*127).tolist())
        stats=motion_metrics(q,xyz,uv,curve,s,e,event_at) if mode and e-s>=2 else {}
        fixed=sorted({z['id'] for z in old if z['start']<e and z['end']>s})
        item.update(path=path,metrics=stats,original_overlaps=fixed)
        ops.append(item)
        return item

    for o in admitted:
        s,e=o['start'],o['end']; j=names.index(o['object']) if o['object'] in names else None
        if o['operation']=='PICK':
            mode='GRASP'
        elif o['operation']=='PLACE':
            mode='RELEASE' if o['terminal']=='OPEN' else 'MOVE_CLOSED'
        else:
            mode='MOVE_OPEN' if o['terminal']=='OPEN' else 'MOVE_CLOSED'
        reason = (event_op(s,e,mode,j,o.get('event'),o) if mode in ('GRASP','RELEASE')
                  else mode_motion(s,e,mode,j))
        if o['basis'] in ('fixed_fixture','fixed_joint_motion'):
            reason=reason or 'fixed_part_legacy'
        pool='D0' if src=='expert' else 'CF_FULL'
        item=make(s,e,None if reason else mode,j,pool,o['id'],o)
        item['compatibility_reason']=reason
        item['basis']=o['basis']
        if not reason and mode in ('GRASP','RELEASE'):
            strict_interaction[mode].add((e,j))
        for w in BASE[rid]:
            if w['operation_id']==o['id']:
                compat.append((w['t'],item['id'],mode if not reason else None,reason,w['bucket'],o['operation'],o['object'],o['basis']))
    by_mode = {m:np.zeros(n+1,bool) for m in MODE}
    eligible = kp[:] & np.r_[np.arange(n)>=0,False]
    excluded_overlap = fail|unresolved
    failed_traces = defaultdict(list)
    for L in LENS:
        if n<L:
            continue
        s=np.arange(n-L+1); e=s+L
        ok_span=(count_true(~ok,s,e+1)==0)&kp[s]
        net=np.linalg.norm(xyz[e]-xyz[s],axis=1)
        geom=(net>=.02)&(curve[0][e]-curve[0][s]>=.025)&(curve[1][e]-curve[1][s]>=2.)
        good=(count_true(excluded_overlap,s,e)==0)
        free_span=(count_true(~free,s,e+1)==0)&(count_true(~opn,s,e)==0)
        close_span=(count_true(~cls,s,e)==0)
        picks=defaultdict(set)
        for item in ev:
            if item['event'] not in ('GRASP_COMPLETE','RELEASE_COMPLETE') or item.get('object') not in names:
                continue
            end=item['t']; start=end-L
            if start<0 or end>n: continue
            j=names.index(item['object'])
            mode='GRASP' if item['event']=='GRASP_COMPLETE' else 'RELEASE'
            link=next((o for o in admitted if o['end']==end and o['object']==item['object'] and o['start']<=start),None)
            if not (link and (end,j) in strict_interaction[mode]):
                failed_traces[mode].append((start,end,'no_admitted_event_parent'))
                continue
            reason=event_op(start,end,mode,j,item,link)
            if reason or not ok_span[start] or not good[start]:
                failed_traces[mode].append((start,end,reason or 'coordinate_or_original_quality'))
                continue
            picks[mode].add((start,end,j))
        counts['move_open_below_motion_threshold']+=int((ok_span&free_span&~geom).sum())
        counts['move_open_original_quality_overlap']+=int((ok_span&free_span&geom&~good).sum())
        for x,y in zip(s[ok_span&geom&good&free_span],e[ok_span&geom&good&free_span],strict=True):
            # Use a prior sealed clean PICK binding only when this span is its approach.
            target=next((o['object'] for o in admitted if o['operation']=='PICK' and o['start']<=x
                        and y<=(o.get('event') or {}).get('command',-1)),None)
            picks['MOVE_OPEN'].add((int(x),int(y),names.index(target) if target in names else None))
        for j in range(len(names)):
            heldspan=count_true(~airborne[:,j],s,e+1)==0
            counts['move_closed_below_motion_threshold']+=int((ok_span&close_span&heldspan&~geom).sum())
            counts['move_closed_original_quality_overlap']+=int((ok_span&close_span&heldspan&geom&~good).sum())
            cand=s[ok_span&geom&good&close_span&heldspan]
            if len(cand):
                drift=np.linalg.norm(relative[cand[:,None]+np.arange(L+1),j]-relative[cand,None,j],axis=2).max(1)
                counts['move_closed_relative_drift']+=int((drift>.02).sum())
                picks['MOVE_CLOSED'].update((int(x),int(x+L),j) for x in cand[drift<=.02])
        for mode, items in sorted(picks.items()):
            for x,y,j in sorted(items,key=lambda z:(z[0],z[1],-1 if z[2] is None else z[2])):
                pool='D5' if src=='cf' else {'MOVE_OPEN':'D1','MOVE_CLOSED':'D2','GRASP':'D3','RELEASE':'D4'}[mode]
                if mode in ('GRASP','RELEASE') and any(o['start']==x and o['end']==y and o['object']==names[j]
                        for o in admitted):
                    counts['local_equals_full_condition']+=1
                    continue
                item=make(x,y,mode,j,pool,f'{x}:{y}:{mode}:{j}')
                by_mode[mode][x:y-15]=True
    legacy_t = defaultdict(set)
    strict_full = defaultdict(set)
    for t,oid,mode,reason,bucket,kind,obj,basis in compat:
        legacy_t[t].add(oid)
        if mode is not None: strict_full[t].add(mode)
    important_events=[x for x in ev if x['event'] in ('GRASP_COMPLETE','RELEASE_COMPLETE')]
    for item in important_events:
        e=item['t']; j=names.index(item['object']) if item.get('object') in names else None
        for t in range(max(0,e-15),min(e+9,n)):
            if t+16>n: continue
            categories=[]
            if t<e<t+16: categories.append('real_boundary')
            if item['event']=='RELEASE_COMPLETE' and t>=e and not held[t].any():
                categories.append('after_release')
                if width[t]<.077: categories.append('after_release_width_below_77mm')
            if item['event']=='GRASP_COMPLETE' and j is not None and t>=e and held[t,j] and objects[t,j,2]-objects[e,j,2]<.02:
                categories.append('low_held_start')
            if item['event']=='GRASP_COMPLETE' and t<=e and e-t<=16 and not held[t].any():
                categories.append('near_grasp_confirmation')
            for category in categories:
                handoff.append((t,e,item['event'],category,int(t in base),int(bool(strict_full[t])),
                                *(int(by_mode[m][t] and kp[t]) for m in MODE)))
        for length in range(1,16):
            t=e-length
            if t<0:continue
            legal=[o for o in ops if o['mode'] in ('GRASP','RELEASE') and o['end']==e and o['start']<=t]
            if length in (4,8,12):
                if legal and kp[t]:
                    kept_tails.extend((o['id'],t,length,item['event'],'isolated_tail') for o in legal)
                else:
                    counts['unsupported_tail_no_compatible_intent_or_geometry']+=1
            elif legal:
                counts['unsupported_tail_length']+=1
    for t in range(max(0,n-15)):
        if t in base or not kp[t]: continue
        here = [m for m in MODE if by_mode[m][t]]
        parents = [o for o in old if o['start']<=t<o['end']]
        rr=sorted({str(x) for o in parents for x in (o.get('reasons') or [])})
        legacy=backups.get(t, {})
        win_reason= ('verified_separate_local_intent' if here else
                     'failed_or_unverified_parent_overlap' if excluded_overlap[t:t+16].any() else
                     'projection_outside_contract' if not ok[t:t+17].all() else
                     'physical_or_event_constraints')
        if here or win_reason!='physical_or_event_constraints':
            trace.append((t,','.join(here),win_reason,';'.join(rr),';'.join(o['id'] for o in parents),json.dumps(legacy)))
    for kind, records in failed_traces.items():
        for s,e,reason in records:
            counts[f'{kind}:{reason}']+=1
    return rid,ops,compat,kept_tails,handoff,trace,dict(counts),np.flatnonzero(kp),spans(free[:-1]&free[1:]&opn),old


SCHEMA = """
CREATE TABLE episode(rowid INTEGER PRIMARY KEY, version TEXT, source TEXT, task INT, episode INT,
                     fork TEXT, source_json TEXT, UNIQUE(version,task,episode));
CREATE TABLE physical(rowid INT,t INT,length INT,baseline INT, PRIMARY KEY(rowid,t,length)) WITHOUT ROWID;
CREATE TABLE operation(id TEXT PRIMARY KEY,rowid INT,pool TEXT,mode TEXT,object TEXT,s INT,e INT,record TEXT);
CREATE INDEX op_group ON operation(pool,rowid,s,e);
CREATE TABLE baseline(rowid INT,t INT,op TEXT,mode TEXT,reason TEXT,bucket TEXT,legacy_kind TEXT,object TEXT,basis TEXT,
                      PRIMARY KEY(rowid,t)) WITHOUT ROWID;
CREATE TABLE tail(op TEXT,t INT,length INT,event TEXT,reason TEXT);
CREATE TABLE handoff(rowid INT,t INT,event_t INT,event TEXT,category TEXT,baseline INT,full INT,open INT,grasp INT,held INT,release INT);
CREATE TABLE provenance(rowid INT,t INT,admitted_modes TEXT,decision TEXT,original_reasons TEXT,original_parents TEXT,review TEXT);
CREATE TABLE original(rowid INT,id TEXT,quality TEXT,reason TEXT,record TEXT);
CREATE TABLE screen(rowid INT,reason TEXT,n INT);
CREATE TABLE coverage(rowid INT,pool TEXT,mode TEXT,length INT,ops INT,condition_windows INT,physical_windows INT,baseline_windows INT);
CREATE TABLE segment(rowid INT,mode TEXT,object TEXT,s INT,e INT);
CREATE TABLE pair_legacy(record TEXT);
CREATE VIEW condition_index AS
 SELECT p.rowid,p.t,p.length,o.id AS operation_id,o.pool,o.mode,o.object,o.s,o.e,'raw' AS path_variant_id
 FROM operation o JOIN physical p ON p.rowid=o.rowid AND p.t BETWEEN o.s AND o.e-16
 WHERE o.pool NOT IN ('D0','CF_FULL')
 UNION ALL
 SELECT b.rowid,b.t,16,o.id,o.pool,o.mode,o.object,o.s,o.e,'raw' FROM baseline b JOIN operation o ON b.op=o.id;
"""


def persist(con,result):
    rid,ops,legacy,tails,handoff,trace,counts,kps,segments,old = result
    row=CATALOG[rid]; b={x[0] for x in legacy}; valid=set(map(int,kps))
    by=defaultdict(list)
    for o in ops:
        by[o['pool'],o['mode'],o['end']-o['start']].append(o)
    con.execute('INSERT INTO episode VALUES(?,?,?,?,?,?,?)',(rid,VERSION[row['source']],row['source'],row['task'],row['episode'],
                 row.get('fork_hash'),json.dumps(row,separators=(',',':'))))
    con.executemany('INSERT INTO operation VALUES(?,?,?,?,?,?,?,?)',
                    ((o['id'],rid,o['pool'],o['mode'],o['object'],o['start'],o['end'],json.dumps(o,separators=(',',':'))) for o in ops))
    p=set(b); summary=[]
    op_windows=defaultdict(set)
    for x in legacy: op_windows[x[1]].add(x[0])
    for (pool,mode,L), items in by.items():
        wins=[(op_windows[o['id']] if pool in ('D0','CF_FULL') else
               valid.intersection(range(o['start'],o['end']-15))) for o in items]
        union=set().union(*wins);p.update(union)
        summary.append((rid,pool,mode,L,len(items),sum(map(len,wins)),len(union),len(union&b)))
    con.executemany('INSERT INTO physical VALUES(?,?,16,?)',((rid,t,int(t in b)) for t in sorted(p)))
    con.executemany('INSERT INTO baseline VALUES(?,?,?,?,?,?,?,?,?)',((rid,*x) for x in legacy))
    con.executemany('INSERT INTO tail VALUES(?,?,?,?,?)',tails)
    con.executemany('INSERT INTO handoff VALUES(?,?,?,?,?,?,?,?,?,?,?)',((rid,*x) for x in handoff))
    con.executemany('INSERT INTO provenance VALUES(?,?,?,?,?,?,?)',((rid,*x) for x in trace))
    con.executemany('INSERT INTO coverage VALUES(?,?,?,?,?,?,?,?)',summary)
    con.executemany('INSERT INTO segment VALUES(?, "MOVE_OPEN",NULL,?,?)',((rid,s,e) for s,e in segments))
    con.executemany('INSERT INTO screen VALUES(?,?,?)',((rid,k,n) for k,n in counts.items()))
    con.executemany('INSERT INTO original VALUES(?,?,?,?,?)',((rid,o['id'],o['quality'],';'.join(o['reasons'] or []),json.dumps(o)) for o in old))


def main(out,workers):
    plan, release = settings()
    with sqlite3.connect(out/'operations.sqlite.build') as con:
        con.executescript(SCHEMA)
        with (release/'cf_62_raw_pairs_rechecked.csv').open(encoding='utf-8-sig') as f:
            con.executemany('INSERT INTO pair_legacy VALUES(?)',((json.dumps(d),) for d in csv.DictReader(f)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, result in enumerate(pool.map(process,sorted(CATALOG),chunksize=8),1):
                persist(con,result)
                if i%250==0: con.commit()
        con.commit()
        assert con.execute('PRAGMA integrity_check').fetchone()==('ok',)
        assert con.execute('SELECT count(*) FROM baseline').fetchone()==(142791,)
    db=out/'operations.sqlite'
    (out/'operations.sqlite.build').rename(db)
    doc=dict(version='V2.1-composable-candidates-v1', split='Train', horizon=16, path_coordinates=[-32,159],
             baseline_manifest=plan['event_release'], baseline_manifest_sha256=plan['event_release_sha256'],
             database=str(db),database_sha256=digest(db),modes=MODE,d6='reverse_pilot/pilot_manifest.json',
             d7='reverse_pilot/pilot_manifest.json + pair_legacy view', conditioning='condition_index; light perturbation on draw',
             trainer_authorized=False, compatible_d0_only=True, legacy_compatibility_pending=True,
             index_key=['source_dataset_version','task-qualified_episode_id','t','length'],
             other_pools=['original (recovery/failed/unknown)','tail','baseline (legacy mode_valid=False)'])
    (out/'manifest.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    main(args.out,args.workers)
