"""Read-only Train inventory of local and potentially reversible motion segments."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from idm_book_sim import local_model
from v2_event_final_build import RESYNC, lines
from wan_robomaster_v0_data import split
from wan_v2_event_contract import project_expanded
from wan_v2_train_geometry import pad_positions

V1=RESYNC.parent/'v2-event-phase1-final-IP5AVtGn'
MODEL=RESYNC.parent/'v2-event-ab-10k-AjwjfPHI'/'Exp_A'
LENGTHS=(16,32,48,64)
CATEGORIES=('Free OPEN','Held CLOSE','Local Grasp','Local Release')
REVERSE=('Reverse free','Reverse pregrasp','Reverse held')
CRITERIA={'min_net_m':.02,'min_arc_m':.025,'min_arc_px':2.,'hold_width_max_m':.077,
          'held_max_local_relative_position_drift_m':.02,
          'approach_future_close_steps':16,'approach_net_progress_m':.02,
          'midpoint_speed_max_m_s':.025,'physics_hz':20}
METRICS=('net_cm','arc_cm','arc_px','mean_turn_degrees','max_turn_degrees',
         'planar_curvature_rad_per_px','spatial_curvature_rad_per_m',
         'z_change_cm','reverse_xyz_component_max_cm','reverse_rot_component_max_rad')
CATALOG={}
EVENTS={}
BASE={}
OPS={}
SOURCE_KEYS={}


def as_json(value):
    return json.dumps(value, default=lambda x: np.asarray(x).tolist(), allow_nan=False, indent=2)


def digest(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=24)
def owners_cf(xml):
    return owners(mujoco.MjModel.from_xml_path(xml))


def owners(model):
    return np.asarray([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(b)) or ''
                       for b in model.geom_bodyid])


def contacts(row,f,names):
    if 'contact_geom_pairs' not in f or 'contact_offsets' not in f:
        return None
    meta=json.loads(f.attrs['provenance'])
    if row['source']=='cf':
        body=owners_cf(meta['xml'])
    else:
        with h5py.File(row['raw']) as raw:
            xml=raw[f"data/demo_{row['episode']}"].attrs['model_file']
            assert sha256(xml.encode()).hexdigest()==row['raw_xml_sha256']
            body=owners(mujoco.MjModel.from_xml_string(local_model(xml)))
    pairs=f['contact_geom_pairs'][:].astype(int)
    offsets=f['contact_offsets'][:]
    assert len(offsets)==row['frames']+1 and offsets[-1]==len(pairs)
    assert not len(pairs) or (pairs.min()>=0 and pairs.max()<len(body))
    hand=np.char.find(body,'gripper0')>=0
    arm=np.char.startswith(body,'robot0_link') & ~np.char.startswith(body,'robot0_link0')
    robot=np.char.startswith(body,'robot0')|hand
    task_masks=np.asarray([(body==name)|np.char.startswith(body,name+'_') for name in names])
    tracked=task_masks.any(0)
    a,b=pairs.T
    def bits(x,y):
        bad=(arm[x]&~robot[y])|(hand[x]&~robot[y]&~tracked[y])
        obstacle=(hand[x]|arm[x])&~robot[y]
        target_external=task_masks[:,x]&~robot[y]
        return np.column_stack((bad,obstacle,target_external.T))
    flags=bits(a,b)|bits(b,a)
    per_frame=np.diff(np.vstack((np.zeros((1,flags.shape[1]),np.int32),
                                 flags.cumsum(0,dtype=np.int32)))[offsets],axis=0)>0
    return per_frame


def count_true(x,start,stop):
    c=np.r_[0,np.asarray(x,dtype=np.int32).cumsum()]
    return c[stop]-c[start]


def curve_data(xyz,uv,q):
    delta=np.diff(xyz,axis=0)
    n=np.linalg.norm(delta,axis=1)
    dn=np.diff(uv,axis=0)
    n2=np.linalg.norm(dn,axis=1)
    uv_unit=dn/np.maximum(n2[:,None],1e-9)
    xyz_unit=delta/np.maximum(n[:,None],1e-9)
    turns=np.r_[0.,np.where((n2[:-1]>=.25)&(n2[1:]>=.25),
        np.arccos(np.clip((uv_unit[:-1]*uv_unit[1:]).sum(1),-1,1)),0.)]
    spatial_turn=np.r_[0.,np.where((n[:-1]>=.001)&(n[1:]>=.001),
        np.arccos(np.clip((xyz_unit[:-1]*xyz_unit[1:]).sum(1),-1,1)),0.)]
    rot=Rotation.from_rotvec(q[:,3:6])
    # Reverse adjacent desired goals in world coordinates; used only to check scale.
    rr=(rot[:-1]*rot[1:].inv()).as_rotvec()
    vel=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)*20.
    return np.r_[0,n.cumsum()],np.r_[0,np.nan_to_num(n2).cumsum()],turns,rr,vel,spatial_turn


def prefix_inclusion(start,stop,t):
    n=np.zeros(t+1,dtype=int)
    np.add.at(n,start,1)
    np.add.at(n,stop,-1)
    return n.cumsum()[:-1]>0


def candidates_summary(s,e,xyz,uv,curve,q,base,inside,kp,limit=16):
    if not len(s):
        return None
    a,ap,turns,rr,vel,spatial_turn=curve
    net_xyz=xyz[e]-xyz[s]
    distance=np.linalg.norm(net_xyz,axis=-1)
    arc=a[e]-a[s]
    arc_pixels=ap[e]-ap[s]
    length=int(e[0]-s[0])
    ix=s[:,None]+np.arange(length)
    sub=np.take(turns,ix[:,1:])
    count=(sub>0).sum(1)
    means=sub.sum(1)/np.maximum(count,1)
    max_rot=np.max(np.abs(rr[ix]),axis=(1,2))
    dp=np.diff(q[:,:3],axis=0)
    max_trans=np.max(np.abs(dp[ix]),axis=(1,2))
    arc_m=(a[e]-a[s]).clip(1e-9)
    metrics=np.column_stack((100*distance,100*arc,arc_pixels,np.rad2deg(means),
        np.rad2deg(sub.max(1)),sub.sum(1)/arc_pixels.clip(1e-9),
        spatial_turn[ix[:,1:]].sum(1)/arc_m,100*net_xyz[:,2],100*max_trans,max_rot)).astype(np.float32)
    direction=np.argmax(abs(net_xyz),axis=1)
    axis=net_xyz[np.arange(len(net_xyz)),direction]
    dir_id=np.where(distance<.01,6,direction*2+(axis<0))
    windows=prefix_inclusion(s,e-limit+1,len(base))
    windows &= kp[:len(base)]
    each=np.count_nonzero(kp[s[:,None]+np.arange(length-limit+1)],axis=1)
    midpoint=s+length//2
    centers=midpoint[kp[midpoint]]
    centers_pair=centers if length>=32 else np.zeros(0,int)
    speed=np.maximum(vel[np.clip(centers_pair-1,0,len(vel)-1)],vel[np.clip(centers_pair,0,len(vel)-1)])
    quiet=centers_pair[speed<=CRITERIA['midpoint_speed_max_m_s']]
    best=int(np.argmax(distance))
    return (len(s),int(each.sum()),int(windows.sum()),int((windows&base).sum()),int(inside.sum()),
            np.bincount(dir_id,minlength=7),metrics,windows,centers_pair,quiet,(int(s[best]),int(e[best]),float(distance[best])))


def process(chunk):
    result=[]
    for rid in chunk:
        r=CATALOG[rid]
        event=EVENTS[rid]['events']
        problems=[]
        with h5py.File(r['path']) as f:
            provenance=json.loads(f.attrs['provenance'])
            assert provenance['source']==r['source'] and provenance['episode']==r['episode']
            names=f['names'].asstr()[:].tolist()
            q=f['proprio'][:];xyz=f['arm_xyz'][:];obs=f['objects'][:];act=f['actions'][:]
            held=f['held'][:].astype(bool);touch=f['touched'][:].astype(bool)
            if r['source']=='expert':
                assert np.array_equal(f['archive_action_index'][:],f['archive_state_index'][:-1])
                goals=f['goal_predicates'][:]
            else:
                assert np.array_equal(f['frame_index'][:],np.arange(len(q)))
                goals=None
            assert len(q)==r['frames']==len(act)+1 and np.isfinite(q).all() and np.isfinite(act).all()
            cam=f['camera_position'][0,0],f['camera_rotation'][0,0],f['camera_fovy'][0]
            assert np.allclose(f['camera_position'][:,0],cam[0],rtol=0,atol=1e-8)
            uv,uvok=project_expanded(xyz,*cam)
            _,kp=project_expanded(pad_positions(q),*cam)
            kvalid=kp.all(1)
            try:
                collision=contacts(r,f,names)
            except (FileNotFoundError,ValueError,OSError) as ex:
                problems.append(str(ex).splitlines()[0])
                collision=None
        n=len(act)
        unknown=collision is None
        quiet=np.zeros((n+1,2+len(names)),bool) if unknown else collision
        cmd=act[:,-1]
        neutral_cmd=(np.abs(cmd)<1e-8)
        act_valid=(np.abs(act)<=1.00001).all(1)
        empty=~(held|touch).any(1)
        hold_commands=cmd>0
        open_commands=cmd<0
        free_phys=empty&~quiet[:,1]
        free_act=open_commands&act_valid
        w=np.abs(q[:,6:]).sum(-1)
        held_safe=(held & (held.sum(1)==1)[:,None] & (w<=.077)[:,None] &
                   ~(touch & ~held).any(1)[:,None]&~quiet[:,0,None])
        reverse_air_held=held_safe & ~quiet[:,2:]
        curve=curve_data(xyz,uv,q)
        a,ap,*_=curve
        relative_held=(obs-xyz[:,None])@Rotation.from_rotvec(q[:,3:6]).as_matrix()
        seen_base=np.zeros(n+1,bool)
        base_windows=BASE.get(rid,[])
        if base_windows:
            seen_base[[s for s,_,_,_ in base_windows]]=True
        basecounts=Counter()
        baseexp=Counter()
        for t,kind,terminal,exp in base_windows:
            key=f'{kind} {terminal}'
            basecounts[key]+=1
            baseexp[key]+=exp
            sl=slice(t,t+17)
            if kind=='MOVE' and terminal=='OPEN' and (free_phys[sl].all() and free_act[t:t+16].all()) and not unknown:
                basecounts['MOVE OPEN physically clear throughout']+=1
                baseexp['MOVE OPEN physically clear throughout']+=exp
            carry_drift=np.linalg.norm(relative_held[sl]-relative_held[t],axis=-1).max(0)
            if kind=='MOVE' and terminal=='CLOSE' and ((held_safe[sl].all(0)&(
                    carry_drift<=CRITERIA['held_max_local_relative_position_drift_m'])).any()
                    and (hold_commands&act_valid)[t:t+16].all()) and not unknown:
                basecounts['MOVE CLOSE continuously held throughout']+=1
                baseexp['MOVE CLOSE continuously held throughout']+=exp
        section=[]
        unions=defaultdict(set)
        rev_unions=defaultdict(set)
        rev_starts=defaultdict(set)
        originals=OPS.get(rid,[])
        pick_events=[ev for ev in event if ev['event']=='GRASP_COMPLETE' and ev.get('object') in names and ev.get('command') is not None]
        for L in LENGTHS:
            if n<L:
                continue
            s=np.arange(n-L+1)
            e=s+L
            xyz_net=np.linalg.norm(xyz[e]-xyz[s],axis=1)
            valid=(count_true(~uvok,s,e+1)==0)&kvalid[s]
            enough=(xyz_net>=CRITERIA['min_net_m'])&((a[e]-a[s])>=CRITERIA['min_arc_m'])&((ap[e]-ap[s])>=CRITERIA['min_arc_px'])
            healthy=valid & (count_true(~act_valid,s,e)==0)
            free=healthy & enough & (count_true(~free_phys,s,e+1)==0)&(count_true(~free_act,s,e)==0)
            hold=healthy&enough&(count_true(~hold_commands,s,e)==0)
            held_spans=np.column_stack([count_true(~held_safe[:,j],s,e+1)==0 for j in range(len(names))])
            held_rev=np.column_stack([count_true(~reverse_air_held[:,j],s,e+1)==0 for j in range(len(names))])
            valid_carry=hold&held_spans.any(1)
            carry_starts=s[valid_carry]
            rel_positions=relative_held[carry_starts[:,None]+np.arange(L+1)]
            rel_drift=np.linalg.norm(rel_positions-relative_held[carry_starts,None],axis=-1).max(1)
            carry_ok=np.zeros_like(held_spans)
            carry_ok[valid_carry]=rel_drift<=CRITERIA['held_max_local_relative_position_drift_m']
            pick=np.zeros(len(s),bool)
            release=np.zeros(len(s),bool)
            release_unknown=0
            pre=np.zeros(len(s),bool)
            for ev in pick_events:
                z,c=ev['t'],ev['command']
                j=names.index(ev['object'])
                idx=z-L
                if 0<=idx<=c<n and c<z and not held[idx].any() and z-2>=idx:
                    pick[idx]=(healthy[idx] and c>idx and open_commands[idx:c].all() and
                               hold_commands[c:z].all() and held[z-2:z+1,j].all() and
                               not (touch[idx:z+1]&~np.eye(len(names),dtype=bool)[j]).any() and
                               not quiet[idx:z+1,0].any())
                valid_pre=(e<=c)&(c-e<=CRITERIA['approach_future_close_steps'])
                dist=np.linalg.norm(xyz-obs[:,j],axis=1)
                pre|=valid_pre & ((dist[s]-dist[e])>=CRITERIA['approach_net_progress_m'])
            for ev in (x for x in event if x['event']=='RELEASE_COMPLETE'):
                z,c=ev['t'],ev.get('command')
                if ev.get('object') not in names or c is None:
                    continue
                j=names.index(ev['object']); idx=z-L
                if not (0<=idx<c<z and z<=n and c+3<=z):
                    continue
                if not (healthy[idx] and held[idx:c+1,j].all() and
                        hold_commands[idx:c].all() and open_commands[c:z].all() and
                        not (held[z-2:z+1,j]|touch[z-2:z+1,j]).any() and not quiet[idx:z+1,0].any()):
                    continue
                if goals is not None:
                    from_native=SOURCE_KEYS[(r['task'],r['episode'])]
                    gi=[i for i,g in enumerate(from_native) if g[1]==ev['object']]
                    success=bool(goals[z,gi].all()) if gi else None
                else:
                    success=ev.get('goal_verified')
                release[idx]|=success is True
                release_unknown+=success is None
            modes={
                'Free OPEN':free,'Held CLOSE':hold&(held_spans&carry_ok).any(1),'Local Grasp':pick,'Local Release':release,
                'Reverse free':free&~pre&kvalid[e], 'Reverse pregrasp':free&pre&kvalid[e],
                'Reverse held':hold&(held_rev&carry_ok).any(1)&kvalid[e],
            }
            for kind,flag in modes.items():
                ids=s[flag]
                if not len(ids):
                    continue
                stops=e[flag]
                inside=np.zeros(len(ids),bool)
                for lo,hi in originals:
                    inside|=(ids>=lo)&(stops<=hi)
                proof=candidates_summary(ids,stops,xyz,uv,curve,q,seen_base,inside,kvalid)
                ns,draw,nw,old,within,dirs,vectors,win,mid,quiet_states,best=proof
                status='contact_unknown' if unknown else 'observed_clear'
                section.append((kind,L,status,ns,draw,nw,old,within,dirs,vectors,best))
                if not unknown:
                    group=rev_unions if kind in REVERSE else unions
                    group[kind].update(np.flatnonzero(win).tolist())
                    if kind in REVERSE:
                        rev_starts[kind].update(mid.tolist())
                        rev_starts[kind+'_quiet'].update(quiet_states.tolist())
                if kind in REVERSE and not unknown:
                    section.append((kind,L,'mids',len(mid),len(quiet_states),0,0,0,dirs,None,best))
            if release_unknown:
                section.append(('Local Release',L,'goal_unknown',release_unknown,0,0,0,0,np.zeros(7,int),None,None))
        result.append(dict(row=rid,source=r['source'],task=r['task'],episode=r['episode'],
            fork=r.get('fork_hash'),frames=n+1,unknown=unknown,problems=problems,neutral_cmd=int(neutral_cmd.sum()),
            base_counts=basecounts,base_exp=baseexp,section=section,
            unique={k:(len(v),sum(seen_base[list(v)])) for k,v in (unions|rev_unions).items()},
            local_union=(len(set.union(set(),*unions.values())),sum(seen_base[list(set.union(set(),*unions.values()))])),
            reverse_union=(len(set.union(set(),*rev_unions.values())),sum(seen_base[list(set.union(set(),*rev_unions.values()))])),
            reverse_starts={k:len(v) for k,v in rev_starts.items()},
            reverse_midpoint_total=len(set.union(set(),*(v for k,v in rev_starts.items() if not k.endswith('_quiet')))),
            reverse_quiet_total=len(set.union(set(),*(v for k,v in rev_starts.items() if k.endswith('_quiet'))))))
    return result


def reduce_results(out,records):
    sums=defaultdict(Counter)
    episode=defaultdict(set)
    forks=defaultdict(set)
    vectors=defaultdict(list)
    best={}
    candidates=[]
    for r in records:
        source=r['source']
        stamp=(r['task'],r['episode'])
        for (kind,L,status,count,draw,nw,old,within,dirs,values,representative) in r['section']:
            key=source,kind,L,status
            sums[key].update({'segments':count,'condition_windows':draw,'unique_physical_windows':nw,
                              'covered_old_windows':old,'segments_inside_at_least_one_admitted_operation':within})
            episode[key].add(stamp)
            if r['fork'] is not None:
                forks[key].add(r['fork'])
            if status in ('observed_clear','contact_unknown'):
                sums[key].update(dict(zip(('x+','x-','y+','y-','z+','z-','near_zero'),map(int,dirs),strict=True)))
            if values is not None and status=='observed_clear':
                vectors[key].append(values)
            if status=='observed_clear' and representative and (L==32 or kind.startswith('Local')):
                drawkey=(source,kind)
                point=representative
                if drawkey not in best or abs(point[2]-.12)<abs(best[drawkey]['net_m']-.12):
                    best[drawkey]=dict(row=r['row'],source=source,kind=kind,task=r['task'],episode=r['episode'],
                        length=L,start=point[0],end=point[1],net_m=point[2])
    for key,count in sorted(sums.items()):
        source,kind,L,status=key
        pct={}
        if vectors[key]:
            q=np.quantile(np.concatenate(vectors[key]),(.1,.5,.9,.99),axis=0).T.tolist()
            pct=dict(zip(METRICS,q,strict=True))
        candidates.append(dict(source=source,kind=kind,length=L,status=status,segments=count['segments'],
            independent_episodes=len(episode[key]),forks=len(forks[key]) if source=='cf' else None,
            conditioned_sliding_windows=count['condition_windows'],unique_physical_windows=count['unique_physical_windows'],
            same_physical_windows_in_baseline=count['covered_old_windows'],
            physical_windows_outside_baseline=count['unique_physical_windows']-count['covered_old_windows'],
            segments_inside_admitted_operation=count['segments_inside_at_least_one_admitted_operation'],
            directions={k:count[k] for k in ('x+','x-','y+','y-','z+','z-','near_zero')},quantiles_P10_P50_P90_P99=pct))
    save_csv(out/'motion_coverage.csv',candidates)
    modes={}
    for source in ('expert','cf'):
        rr=[r for r in records if r['source']==source]
        bc=Counter();be=Counter()
        local=Counter();reverse=Counter()
        midpoint=Counter()
        for r in rr:
            bc.update(r['base_counts']);be.update(r['base_exp'])
            midpoint.update(r['reverse_starts'])
            for k,(n,old) in r['unique'].items():
                counter=reverse if k in REVERSE else local
                counter[k+'_unique']+=n; counter[k+'_overlap_baseline']+=old
            for tag,counter in (('local_union',local),('reverse_union',reverse)):
                n,old=r[tag];counter['all_categories_and_lengths_deduplicated']+=n;counter['all_overlap_baseline']+=old
        modes[source]=dict(episodes=len(rr),frames=sum(r['frames'] for r in rr),
            contact_unknown_episodes=sum(r['unknown'] for r in rr),
            contact_problem_examples=[r['problems'][0] for r in rr if r['problems']][:5],
            neutral_cmd_steps=sum(r['neutral_cmd'] for r in rr),baseline_windows=dict(bc),actual_exp_a_exposures=dict(be),
            local_windows=dict(local),reverse_windows=dict(reverse),reverse_midpoints_by_category=dict(midpoint),
            reverse_unique_midpoint_states=sum(r['reverse_midpoint_total'] for r in rr),
            reverse_unique_low_speed_midpoints=sum(r['reverse_quiet_total'] for r in rr))
    mainfile=out/'motion_coverage.json'
    mainfile.write_text(as_json(dict(criteria=CRITERIA,basis='20Hz audited contact, not collision guarantees',
        lengths=LENGTHS,summary=modes,rows=candidates,representative=list(best.values())))+'\n')
    print(as_json(modes),flush=True)


def main(out,workers):
    plan=json.loads((MODEL/'candidate_config.json').read_text())
    release=Path(plan['event_release'])
    manifest=json.loads((release/'manifest.json').read_text())
    assert digest(release/'manifest.json')==plan['event_release_sha256']
    assert digest(MODEL/'global_schedule.npz')==plan['schedule_sha256']
    legal=split('train')
    experts={tuple(x) for x in legal['experts']}
    cf=set(legal['samples'])
    rows=list(lines(Path(plan['episode_index'])))
    for r in rows:
        if r['source']=='expert':
            assert (r['task'],r['episode']) in experts
        else:
            assert r['episode'] in cf and r['context'] in legal['contexts']
        CATALOG[r['row']]=r
    assert Counter(r['source'] for r in rows)=={'expert':442,'cf':3399}
    EVENTS.update({r['row']:r for r in lines(V1/'episodes.jsonl') if r['row'] in CATALOG})
    SOURCE_KEYS.update({(r['task'],r['episode']):r['goals'] for r in lines(RESYNC/'expert_native.jsonl')
                        if (r['task'],r['episode']) in experts})
    assert set(EVENTS)==set(CATALOG)
    allowed_ops={}
    for ops_path in (release/'expert_operations_raw.jsonl.gz',V1/'operations.jsonl'):
        for o in lines(ops_path):
            if o['source']==('expert' if ops_path.suffix=='.gz' else 'cf'):
                allowed_ops[o['id']]=(o['start'],o['end'])
    with np.load(MODEL/'global_schedule.npz') as f:
        exposures=np.bincount(f['ids'].ravel(),minlength=76364)
        assert sum(exposures)==640000
    used=defaultdict(set)
    for source,denominator in (('expert',76364),('cf',66427)):
        path=release/f'{source}_16_index.jsonl.gz'
        assert digest(path)==manifest['files'][path.name]
        count=0
        for i,x in enumerate(lines(path)):
            rid=x['row']
            assert x['task']==CATALOG[rid]['task'] and CATALOG[rid]['source']==source and x['length']==16
            BASE.setdefault(rid,[]).append((x['t'],x['operation'],x['terminal'],int(exposures[i]) if source=='expert' else 0))
            used[rid].add(x['operation_id'])
            count+=1
        assert count==denominator
    OPS.update({rid:[allowed_ops[op] for op in ids] for rid,ids in used.items()})
    print('validated Train sources and candidate counts',flush=True)
    ordering=sorted(CATALOG,key=lambda k:(CATALOG[k]['source'],CATALOG[k]['task'],k))
    groups=[ordering[i:i+32] for i in range(0,len(ordering),32)]
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,part in enumerate(pool.map(process,groups)):
            results.extend(part)
            if i%20==19:
                print('aggregated',len(results),'Train episodes',flush=True)
    reduce_results(out,results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    main(a.out,a.workers)
