"""Independent semantic mapping and physical review of the frozen Expert baseline."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from idm_book_sim import local_model
from libero10_val_trace import COLLISION_N
from pilot_wan_robomaster_rebuild import STATE_KIND
from v2_event_final_build import RESYNC, read_episode, verify_held_interval
from v2_event_prescription_physics import body_geoms, find_body, record_contacts
from v2_event_prescription_review import SUPPORTED, physical_gaps, target_suffix
from v21_pre_audit_motion import digest, lines
from wan_robomaster_v0_data import split
from wan_v2_event_contract import condition_path, project_expanded
from wan_v2_train_geometry import pad_positions

BASE=Path('/ML-vePFS/novel_rd/jesse/experiments/v21-composable-3oMMrQPq')
PRES=BASE.parent/'v2-event-phase1-final-prescription-bmFXhfPC'
FIXED={'open','close','turnon','turnoff'}
PLACE={'in','on'}
OLD_COUNTS={'other_contact':13862,'not_open_empty_contact_clear':6612,
            'release_continuity_unverified':3752,'hold_interrupted_or_external_support':2455,
            'local_target_goal_unverified':634}
SIGN={'MOVE_OPEN':-1,'GRASP':1,'MOVE_CLOSED':1,'RELEASE':-1}
EVENTS={}; NATIVE={}; AUTH={}; PHYSICAL={}; CONTINUITY={}


def inventory():
    permit=set(map(tuple,split('train')['experts']))
    manifest=json.loads((PRES/'manifest.json').read_text())
    d0=BASE/'operations.sqlite'
    seal=json.loads((BASE/'manifest.json').read_text())
    assert digest(d0)==seal['database_sha256'] and digest(PRES/'manifest.json')==seal['baseline_manifest_sha256']
    for r in lines(RESYNC/'expert_native.jsonl'):
        assert (r['task'],r['episode']) in permit
        NATIVE[r['task'],r['episode']]=r
    from v21_build_operations import V1
    for row in lines(V1/'episodes.jsonl'):
        if row['source']=='expert':
            assert (row['task'],row['episode']) in permit
            EVENTS[row['row']]=row['events']
    final=PRES/'expert_operations_raw.jsonl.gz'
    assert digest(final)==manifest['files'][final.name]
    AUTH.update({o['id']:o for o in lines(final)})
    PHYSICAL.update({r['row']:r for r in lines(PRES/'physical_evidence.jsonl') if (r['task'],r['episode']) in permit})
    CONTINUITY.update({r.get('operation_id') or f"{r['row']}:goal-v1.1":r
                       for r in lines(PRES/'continuity_operation_evidence.jsonl')})
    tasks=defaultdict(list)
    with sqlite3.connect(f'file:{d0}?mode=ro',uri=True) as con:
        for source,rec in con.execute("""SELECT e.source_json,o.record FROM episode e JOIN operation o ON e.rowid=o.rowid
                WHERE e.source='expert' AND o.pool='D0' AND o.mode IS NULL ORDER BY e.rowid,o.s"""):
            r,o=json.loads(source),json.loads(rec)
            assert (r['task'],r['episode']) in permit and o['legacy_id'] in AUTH
            tasks[r['row']].append((r,o))
    return tasks


class Review:
    def __init__(self,row):
        self.row=row
        self.native=NATIVE[row['task'],row['episode']]
        self.event=EVENTS[row['row']]
        with h5py.File(row['raw'],'r') as f:
            xml=f[f"data/demo_{row['episode']}"].attrs['model_file']
        assert sha256(xml.encode()).hexdigest()==row['raw_xml_sha256']
        self.model=mujoco.MjModel.from_xml_string(local_model(xml))
        self.data=mujoco.MjData(self.model)
        self.force=np.zeros(6)
        m=self.model
        self.named_bodies=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i) or '<world>' for i in range(m.nbody)]
        self.geom_body=[self.named_bodies[b] for b in m.geom_bodyid]
        self.robot={i for i,b in enumerate(self.geom_body) if b.startswith(('gripper0','robot0'))}
        self.hand={i for i,b in enumerate(self.geom_body) if 'gripper0' in b}
        self.arm={i for i,b in enumerate(self.geom_body) if b.startswith('robot0_link') and not b.startswith('robot0_link0')}
        with h5py.File(row['path'],'r') as f:
            self.camera=read_episode(row,f)
            self.names=f['names'].asstr()[:].tolist()
            self.a,self.q,self.pad,self.xyz,self.held,self.touch,self.goals=(
                f[k][:] for k in ('actions','proprio','arm_xyz','objects','held','touched','goal_predicates'))
            self.pairs=f['contact_geom_pairs'][:]
            self.offset=f['contact_offsets'][:]
            self.states=f['sim_integration_state'][:]
            self.site=f['site_rgba'][:]
            self.mask_any=np.any(f['mask_bits'][:,1:]!=0,axis=(2,3))
        self.sign=np.sign(self.a[:,6])
        self.width=np.abs(self.q[:,6:]).sum(1)
        self.relative=(self.xyz-self.pad[:,None])@Rotation.from_rotvec(self.q[:,3:6]).as_matrix()
        self.uv,self.uvok=project_expanded(self.pad,*self.camera)
        self.keys_ok=project_expanded(pad_positions(self.q),*self.camera)[1].all(1)
        self.geoms={};self.goal_defs=self.native['goals']
        self.frames={}

    def geoms_for(self, name):
        if name not in self.geoms:
            try: ids=body_geoms(self.model,find_body(self.model,name))
            except ValueError: ids=set()
            direct={i for i,x in enumerate(self.geom_body) if x==name or x.startswith(name+'_')}
            self.geoms[name]=direct or ids
        return self.geoms[name]

    def goal_indices(self,name,kinds):
        return [i for i,g in enumerate(self.goal_defs) if len(g)>1 and g[1]==name and g[0] in kinds]

    def frame(self,t):
        if t not in self.frames:
            m,d=self.model,self.data
            m.site_rgba[:]=self.site[t]
            mujoco.mj_setState(m,d,self.states[t],STATE_KIND);mujoco.mj_forward(m,d)
            contacts=d.contact[:d.ncon]
            pairs=np.asarray([(int(k.geom1),int(k.geom2)) for k in contacts],np.int32).reshape(-1,2)
            assert np.array_equal(pairs,self.pairs[self.offset[t]:self.offset[t+1]]),(self.row['row'],t)
            robot_contacts=[]
            for i,c in enumerate(contacts):
                if c.efc_address<0:continue
                a,b=int(c.geom1),int(c.geom2)
                if b in self.robot:a,b=b,a
                if a not in self.arm|self.hand or b in self.robot:continue
                mujoco.mj_contactForce(m,d,i,self.force)
                robot_contacts.append((a,b,float(self.force[0])))
            support=record_contacts(m,d,contacts,self.named_bodies,self.robot,self.force)
            self.frames[t]=(robot_contacts,support)
        return self.frames[t]

    def object_evidence(self,name,s,e):
        existing=PHYSICAL.get(self.row['row'],{}).get('frames',{}).get(name,{})
        j=self.names.index(name)
        goal_ids=self.goal_indices(name,PLACE)
        obj=self.geoms_for(name)
        dst={k:i for i in goal_ids for k in self.geoms_for(self.goal_defs[i][2])}
        b=find_body(self.model,name)
        weight=float(self.model.body_subtreemass[b]*np.linalg.norm(self.model.opt.gravity))
        answer={}
        for t in range(s,e+1):
            if str(t) in existing:
                answer[t]=existing[str(t)]
                continue
            _,support=self.frame(t);loads=defaultdict(float)
            for i in obj:
                for geom,body,force in support[i]:
                    idx=() if geom not in dst else (dst[geom],)
                    loads[body,idx]+=force
            rows=[(body,force,list(idx)) for (body,idx),force in loads.items() if force>=.1*weight]
            goal=bool(goal_ids and self.goals[t,goal_ids].all())
            on_goal=any(ids and all(self.goals[t,ids]) for _,_,ids in rows)
            answer[t]=dict(held=bool(self.held[t,j]),touch=bool(self.touch[t,j]),support=rows,target_support=on_goal,
                target_predicate=goal,width=float(self.width[t]),pos=self.xyz[t,j].tolist(),arm=self.pad[t].tolist(),
                command_before=float(self.sign[max(0,t-1)]))
        return answer

    def semantically_map(self,o,accepted):
        """Return the intent candidate independently of incidental contact or carried-object quality."""
        s,e=o['start'],o['end']
        event=accepted.get('event') or {}
        ev=event.get('event')
        name=o['object']; terminal=o['terminal']
        if o['legacy_id']!=accepted['id'] or event and event.get('t')!=e:
            return None,name,'event_interval_not_aligned'
        if o['pool']!='D0' or e-s<16:
            return None,name,'not_complete_expert_operation'
        if ev=='GRASP_COMPLETE':
            return 'GRASP',name,'observed_grasp_completion'
        if ev=='RELEASE_COMPLETE':
            return 'RELEASE',name,'observed_physical_detachment'
        if terminal=='CLOSE' and (o['basis']=='continuous_local_hold' or ev in ('GOAL_COMPLETE_HELD','GOAL_COMPLETE_TARGET_SUPPORTED')):
            return 'MOVE_CLOSED',name,'continuous_close_motion_or_goal_arrival'
        if terminal=='OPEN' and o['basis'] in ('verified_terminal_free_goal','free_space_motion'):
            fixed=[]
            for i,g in enumerate(self.goal_defs):
                if len(g)<2 or g[0] not in FIXED or g[1] not in self.names or not self.goals[e,i]:continue
                rises=np.flatnonzero(~self.goals[s:e,i]&self.goals[s+1:e+1,i])+s+1
                if len(rises):
                    fixed.append((g[1],i,rises.tolist()))
            matches=[]
            for target,k,rises in fixed:
                geoms=self.geoms_for(target)
                contacts=[t for t in range(s,e+1) if self.touch[t,self.names.index(target)] or
                          any((a in self.hand and b in geoms) or (b in self.hand and a in geoms)
                              for a,b in self.pairs[self.offset[t]:self.offset[t+1]])]
                if any(abs(t-u)<=1 for t in contacts for u in rises):
                    matches.append((target,k,rises,contacts))
            if len({x[0] for x in matches})>1:
                return None,None,'multiple_verified_fixture_targets'
            if matches:
                self.fixture=matches[0]
                return 'MOVE_OPEN',matches[0][0],'fixed_part_contact_and_native_transition'
            return 'MOVE_OPEN',None,'open_motion_no_bound_target'
        return None,name,'terminal_or_event_semantics_unresolved'

    def support_quality(self,o,mode,name):
        s,e=o['start'],o['end']; old=AUTH[o['legacy_id']]
        event=old.get('event') or {}
        expected=event.get('command')
        if mode not in ('RELEASE','MOVE_CLOSED'):
            return 'accepted',{},None
        j=self.names.index(name)
        if mode=='RELEASE':
            if expected is None or not s<=expected<e or not self.held[s,j]:
                return 'needs_resplit',{},'missing_valid_initial_hold_or_OPEN_transition'
            if not ((self.sign[s:expected]>0).all() and (self.sign[expected:e]<0).all()):
                return 'needs_resplit',{},'release_interval_has_incompatible_command_subsegment'
            if self.held[e-2:e+1,j].any() or self.touch[e-2:e+1,j].any() or (self.width[e-2:e+1]-self.width[expected]<.002).any():
                return 'needs_resplit',{},'physical_detachment_conflict'
            stop=expected
        else:
            if not (self.sign[s:e]>0).all():
                return 'needs_resplit',{},'close_motion_contains_open_or_neutral'
            stop=e
            # Use the existing V2.1 gripper-frame slip measure. A changed relation
            # during named target support needs positive support evidence.
            material=np.linalg.norm(self.relative[s:e+1,j]-self.relative[s,j],axis=1)>.02
            drift_times=np.flatnonzero(material&self.held[s:e+1,j])+s
            if len(drift_times):
                support=self.object_evidence(name,int(drift_times[0]),e)
                unbounded=[int(t) for t in drift_times if not support[t]['target_support']]
                if unbounded:
                    return 'still_legacy',dict(gripper_relative_drift_above_20mm_frames=unbounded), 'grip_frame_slip_without_verified_support'
        if old.get('prescription_review')=='verified_fixed_fixture_manipulation':
            proof=CONTINUITY.get(o['legacy_id'],{})
            if proof.get('qualified') and proof.get('category')=='verified_fixed_fixture_manipulation':
                return 'accepted',dict(v11_continuity=proof['category'],support_gaps=proof.get('gaps',[])),None
        verified,bridged=verify_held_interval(s,stop,j,self.held,self.touch,self.q,self.xyz,self.pad,self.a,True)
        drop=[x for x in self.event if x['event']=='DROP' and x.get('object')==name and s<x['t']<=stop]
        if verified and not drop:
            return 'accepted',dict(held_evidence='continuous_or_existing_bilateral_short_bridge',bridged_frames=bridged),None
        proof=CONTINUITY.get(o['legacy_id'],{})
        if (proof.get('accepted_goal_mode')=='target_supported_at_archive_terminal'
                and proof.get('interval_start')==s and proof.get('interval_end')==stop
                and proof.get('post_pick_physically_admissible') and not any(g['classification'] not in SUPPORTED for g in proof['gaps'])):
            return 'accepted',dict(v11_continuity=proof['accepted_goal_mode'],support_gaps=proof['gaps'],
                                   terminal_support=proof['final_support_contacts']),None
        archived=proof.get('qualified') and proof.get('category')==old.get('prescription_review')
        if archived and all(x['classification'] in SUPPORTED for x in proof.get('gaps',[])) and not drop:
            return 'accepted',dict(v11_continuity=proof['category'],support_gaps=proof['gaps']),None
        node=self.object_evidence(name,s,stop)
        gap=physical_gaps(node,s,stop)
        evidence=dict(held_evidence='resync_support_force_review',support_gaps=gap,drops=drop)
        if any(g['classification']=='confirmed_unsupported_fall_or_loss' for g in gap):
            return 'true_anomaly',evidence,'confirmed_unsupported_fall_or_slip'
        if all(g['classification'] in SUPPORTED for g in gap):
            return 'accepted',evidence,None
        return 'still_legacy',evidence,'positive_hold_or_named_support_evidence_missing'

    def release_result(self,o,name):
        s,e=o['start'],o['end']; accepted=AUTH[o['legacy_id']]
        ev=accepted['event']; j=self.names.index(name)
        goal=self.goal_indices(name,PLACE)
        fixed=self.goal_indices(name,FIXED)
        if accepted.get('prescription_review')=='verified_fixed_fixture_manipulation' and fixed:
            goal=fixed
        if not goal:
            return 'still_legacy',{},'no_scoped_object_goal'
        if self.goals[e,goal].all():
            return 'accepted',dict(detached_t=e,placement_confirmed_t=e,goal_definition=[self.goal_defs[i] for i in goal]),None
        horizon=min(len(self.q)-1,e+8)
        originally_verified=ev.get('goal_frame')
        destination=set().union(*(self.geoms_for(self.goal_defs[i][2]) for i in goal if len(self.goal_defs[i])>2))
        # Reuse the historical event look-ahead, but require an uncorrected stable positive suffix.
        for t in range(e+1,horizon+1):
            if self.touch[t,j] or self.held[t,j] or self.sign[t-1]>=0:
                return 'needs_resplit',dict(detached_t=e,intervention_t=t,archived_goal_t=originally_verified), 'target_touched_or_close_before_settling'
            if any(b in destination and f>1e-6 for _,b,f in self.frame(t)[0]):
                return 'needs_resplit',dict(detached_t=e,intervention_t=t,archived_goal_t=originally_verified), 'destination_contact_before_settling'
            if t<e+3 or not self.goals[t-2:t+1,goal].all():
                continue
            pos=self.xyz[t-2:t+1,j]
            if np.linalg.norm(pos-pos[-1],axis=1).max()>.012:
                continue
            return 'accepted',dict(detached_t=e,placement_confirmed_t=t,archived_goal_t=originally_verified,
                     settling_controls=t-e,goal_definition=[self.goal_defs[i] for i in goal]),None
        return 'still_legacy',dict(detached_t=e,archived_goal_t=originally_verified,search_through=horizon), 'uncorrected_stable_goal_not_verified'

    def contact_quality(self,o,mode,name):
        s,e=o['start'],o['end']
        intended=self.geoms_for(name) if name else set()
        evidence=defaultdict(lambda:[0.,set(),set()])
        tracked={n:self.geoms_for(n) for n in self.names if n!=name}
        for t in range(s,e+1):
            for a,b in self.pairs[self.offset[t]:self.offset[t+1]]:
                if b in self.robot:a,b=b,a
                if a not in self.arm|self.hand or b in self.robot:continue
                if b in intended and a in self.hand:
                    continue
                force=next((f for p,q,f in self.frame(t)[0] if p==a and q==b),0.)
                label=next((n for n,gs in tracked.items() if b in gs),None)
                key=(('arm' if a in self.arm else 'fingers'),self.geom_body[b],label)
                ev=evidence[key];ev[0]=max(ev[0],force);ev[1].add(t);ev[2].add(self.geom_body[a])
        entries=[]; anomaly=False; uncertain=False
        for (part,body,off),(force,times,links) in evidence.items():
            ts=sorted(times); displacement=None
            if off:
                j=self.names.index(off)
                a=self.xyz[max(s,ts[0]-1),j]
                b=self.xyz[ts[0]:min(e+1,ts[-1]+4),j]
                displacement=float(np.linalg.norm(b-a,axis=1).max())
            goal_loss=False
            if off:
                ids=self.goal_indices(off,PLACE|FIXED)
                goal_loss=any(self.goals[max(s,ts[0]-1),i] and not self.goals[e,i] for i in ids)
            adverse=bool(goal_loss or off and displacement>=.02 and force>=COLLISION_N)
            # The existing obstacle-force threshold is review evidence. High load alone is not a proved failure.
            alert=bool(force>=COLLISION_N)
            anomaly|=adverse
            uncertain|=alert and not adverse
            entries.append(dict(link=sorted(links),against=body,other_object=off,t0=ts[0],t1=ts[-1],observations=len(ts),
                      peak_force_n=force,other_object_motion_m=displacement,native_goal_lost=goal_loss,
                      classification='adverse' if adverse else 'needs_contact_review' if alert else 'incidental_or_expected'))
        entries.sort(key=lambda r:(r['t0'],-r['peak_force_n']))
        if anomaly:return 'true_anomaly',entries,'other_object_displaced_or_its_goal_lost'
        if uncertain:return 'still_legacy',entries,'off_target_force_without_sufficient_nondestructive_evidence'
        return 'accepted',entries,None

    def review(self,o):
        accepted=AUTH[o['legacy_id']]; self.fixture=None
        s,e=o['start'],o['end']; ev=accepted.get('event') or {}
        mode,name,semantic=self.semantically_map(o,accepted)
        decision=dict(op=o['id'],row=o['row'],source=o['source'],task=o['task'],episode=o['episode'],
             old_reason=o['compatibility_reason'],legacy_id=o['legacy_id'],start=s,end=e,
             source_terminal=o['terminal'],original_object=o['object'],mapped_mode=mode,mapped_object=name,
             intent_basis=semantic,final_v11_quality=accepted['quality'],final_v11_review=accepted.get('prescription_review'),
             original_event=ev,quality_evidence={},contact_evidence=[])
        def stop(kind,why):
            return decision|dict(disposition=kind,decision_reason=why)
        if not mode:
            return stop('needs_resplit' if semantic=='multiple_verified_fixture_targets' else 'still_legacy',semantic)
        if not self.uvok[s:e+1].all() or not np.all(np.isfinite(self.a[s:e])) or not (np.abs(self.a[s:e])<=1.00001).all():
            return stop('true_anomaly','invalid_original_coordinates_or_action')
        if (o['terminal']=='CLOSE')!=(SIGN[mode]>0):
            return stop('needs_resplit','mode_grip_inconsistent')
        if name is not None:
            if name not in self.names:return stop('still_legacy','target_mask_instance_unregistered')
            j=self.names.index(name)
            if not self.mask_any[s:e+1,j].any():
                return stop('still_legacy','no_mask_evidence_at_any_observation')
        if mode=='MOVE_OPEN':
            if not (self.sign[s:e]<0).all() or self.held[s:e+1].any():
                return stop('needs_resplit','open_motion_includes_held_or_closed_part')
            if self.fixture:
                fixture,k,rises,contacts=self.fixture
                decision['motion_subtype']='verified_fixed_part_interaction'
                decision['quality_evidence'].update(fixture=fixture,scoped_goal=self.goal_defs[k],transition_frames=rises,
                                                      intended_contact_frames=contacts,final_native_success=self.native['terminal_verified_success'])
            elif self.touch[s:e+1].any():
                return stop('needs_resplit','unbound_object_interaction_in_open_motion')
            else:
                decision['motion_subtype']='open_motion_without_intended_object'
        elif mode=='GRASP':
            c=ev.get('command');j=self.names.index(name)
            if c is None or not s<=c<e or self.held[s].any() or not self.held[e-2:e+1,j].all():
                return stop('needs_resplit','missing_clear_grasp_interval_boundaries')
            if not ((self.sign[s:c]<0).all() and (self.sign[c:e]>0).all()):
                return stop('needs_resplit','multiple_gripper_intents_in_original_grasp')
            if self.held[s:e+1].sum(1).max()>1 or (self.held[s:e+1].sum(1)>self.held[s:e+1,j]).any():
                return stop('needs_resplit','different_object_also_held')
        else:
            status,evidence,why=self.support_quality(o,mode,name)
            decision['quality_evidence'].update(evidence)
            if status!='accepted':return stop(status,why)
            if mode=='MOVE_CLOSED':
                goals=self.goal_indices(name,PLACE|FIXED)
                if ev and (not goals or not self.goals[e,goals].all()):
                    return stop('still_legacy','held_termination_has_no_scoped_positive_goal')
                if not (self.held[e,self.names.index(name)] or ev.get('event')=='GOAL_COMPLETE_TARGET_SUPPORTED'):
                    return stop('still_legacy','no_verified_terminal_grip_or_target_support')
            else:
                status,evidence,why=self.release_result(o,name)
                decision['quality_evidence'].update(evidence)
                if status!='accepted':return stop(status,why)
        status,entries,why=self.contact_quality(o,mode,name)
        decision['contact_evidence']=entries
        if status!='accepted':return stop(status,why)
        if mode=='MOVE_OPEN' and decision.get('motion_subtype')=='open_motion_without_intended_object':
            decision['motion_subtype']='open_motion_incidental_contact' if entries else 'free_motion_contact_clear'
        return stop('recovered','evidenced_original_operation')


def review_episode(items):
    r,o=items[0]; scan=Review(r)
    return [scan.review(o) for _,o in items]


def write_csv(path,rows):
    with gzip.open(path,'wt',newline='',encoding='utf-8') if path.suffix=='.gz' else path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(out,workers):
    tasks=inventory()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        entries=[x for group in ex.map(review_episode,tasks.values(),chunksize=4) for x in group]
    (out/'operation_review.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in entries))
    before=BASE/'operations.sqlite'
    con=sqlite3.connect(out/'operations.sqlite')
    with sqlite3.connect(f'file:{before}?mode=ro',uri=True) as src:src.backup(con)
    con.execute('CREATE TABLE revision_expert_operation(op TEXT PRIMARY KEY,disposition TEXT,evidence TEXT)')
    by={r['op']:r for r in entries}
    by_case=Counter(); by_task=Counter(); windows=[]; final_paths=Counter()
    with con:
        raw=con.execute("""SELECT b.rowid,b.t,b.op,b.mode,b.object,b.reason,e.task,e.episode FROM baseline b
                 JOIN episode e ON b.rowid=e.rowid WHERE e.source='expert' ORDER BY e.task,e.episode,b.t""").fetchall()
        for row,t,op,mode,obj,reason,task,episode in raw:
            rev=by.get(op)
            status=rev['disposition'] if rev else 'previously_mapped'
            new=rev['mapped_mode'] if status=='recovered' else mode
            new_obj=rev['mapped_object'] if status=='recovered' else obj
            by_case[reason or 'previously_mapped',status,new or 'LEGACY']+=1
            by_task[task,status,new or 'LEGACY']+=1
            final_paths[new or 'LEGACY']+=1
            windows.append(dict(task=task,episode=episode,row=row,t=t,op=op,old_mode=mode,old_reason=reason,
                 new_mode=new,old_object=obj,new_object=new_obj,disposition=status,
                 decision_reason=rev['decision_reason'] if rev else 'old_mapping_preserved'))
        assert Counter(x['old_reason'] for x in windows if x['old_reason'])==OLD_COUNTS
        assert len(windows)==76364
        for r in entries:
            pk,data=con.execute('SELECT _rowid_,record FROM operation WHERE id=?',(r['op'],)).fetchone()
            o=json.loads(data);status=r['disposition']
            con.execute('INSERT INTO revision_expert_operation VALUES(?,?,?)',(r['op'],status,json.dumps(r,separators=(',',':'))))
            if status!='recovered':continue
            old_path=o['path']
            condition_path(old_path,spatial_samples=True)
            o.update(mode=r['mapped_mode'],object=r['mapped_object'],mode_valid=True,
                     original_compatibility_reason=o.pop('compatibility_reason'),
                     mapping_revision='expert_operation_semantics_v2',offline_quality=r['decision_reason'])
            assert o['path']==old_path
            con.execute('UPDATE operation SET mode=?,object=?,record=? WHERE id=?',
                        (o['mode'],o['object'],json.dumps(o,separators=(',',':')),r['op']))
            con.execute('UPDATE baseline SET mode=?,object=?,reason=NULL WHERE op=?',
                        (o['mode'],o['object'],r['op']))
        # Recompute only the compact Expert D0 coverage aggregates.
        con.execute("DELETE FROM coverage WHERE pool='D0'")
        con.execute("""INSERT INTO coverage SELECT o.rowid,'D0',o.mode,o.e-o.s,count(DISTINCT o.id),count(*),count(*),count(*)
                   FROM baseline b JOIN operation o ON o.id=b.op WHERE o.pool='D0' GROUP BY 1,2,3,4""")
    con.close()
    write_csv(out/'window_review.csv.gz',windows)
    write_csv(out/'old_reason_disposition.csv',[dict(old_reason=a,disposition=b,new_mode=c,windows=n) for (a,b,c),n in sorted(by_case.items())])
    write_csv(out/'task_disposition.csv',[dict(task=a,disposition=b,new_mode=c,windows=n) for (a,b,c),n in sorted(by_task.items())])
    out_manifest=dict(parent_manifest=str(BASE/'manifest.json'),parent_db_sha256=digest(before),database=str(out/'operations.sqlite'),
        database_sha256=digest(out/'operations.sqlite'),final_v11_manifest=str(PRES/'manifest.json'),
        final_v11_manifest_sha256=digest(PRES/'manifest.json'),version='V2.1 expert-mode-mapping-r2',source='Train',
        expert_baseline_windows=76364,local_CF_policy='copy_exact',status='audit_candidate_no_training',
        complete_D0_mode_counts=dict(final_paths),review_operations=len(entries),
        recovered_window_count=sum(by_case[k] for k in by_case if k[1]=='recovered'),
        evidence_policy=dict(contact='existing 5N obstacle review, adverse effect separate',release_settling='historical 8 steps; require three uncorrected positive frames when delayed'))
    (out/'manifest.json').write_text(json.dumps(out_manifest,indent=2)+'\n')
    print(out_manifest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=16)
    a=p.parse_args();main(a.out,a.workers)
