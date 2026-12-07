"""Target-scoped Expert evidence review and Raw-first, 16-step candidate release."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

from v2_event_data import BITS, PRIORITY, blocks, start_fingerprint, window_tags
from v2_event_final_build import dump, lines, read_episode
from v2_event_final_index import write
from v2_event_final_paths import augment, norm, protect, tokens
from v2_event_prescription_physics import RESYNC, V1
from wan_v2_event_contract import condition_path, in_bounds, project_expanded
from wan_v2_train_geometry import pad_positions


def csv_read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pos(rows,key):
    return np.asarray([z[key] for z in rows])


def target_suffix(samples,end):
    """Stable terminal qualifying support on the named positive native goal."""
    v=[samples[t] for t in range(end-2,end+1)]
    p=pos(v,'pos')
    return bool(all(x['target_support'] and x['target_predicate'] for x in v)
                and norm(p-p[-1]).max()<=.012)


def physical_gaps(samples,s,e):
    """Use the old grip gates, with a separate positive support evidence path."""
    stats=[]
    values=[samples[i] for i in range(s,e+1)]
    for a,b in blocks(~pos(values,'held')):
        i=int(s+a);j=int(s+b-1)
        gap=values[a:b]
        last=values[a-1] if a else None
        following=values[b] if b<len(values) else None
        prefix=([last] if last else [])+gap
        bounded=prefix+([following] if following else [])
        xyz=pos(bounded,'pos')
        rel=xyz-pos(bounded,'arm')
        width=pos(bounded,'width')
        support_sets=[{x[0] for x in f['support']} for f in gap]
        common_support=set.intersection(*support_sets)
        vertical_fall=float(np.max(xyz[0,2]-xyz[:,2]))
        gap_target=np.asarray([f['target_support'] for f in gap])
        safe_close=all(z['command_before']>0 for z in bounded) and width.max()<=.077
        still_near=bool(last and norm(rel[1:1+len(gap)]-rel[0]).max()<=.012)
        bracket_close=bool(last and following and safe_close and np.ptp(width)<.002)
        original=bracket_close and len(gap)<=2 and all(z['touch'] for z in gap) and still_near and (
            norm(rel[1:-1]-rel[-1]).max()<=.012)
        # Positive load-bearing evidence substitutes for bilateral contact only in
        # the supported segment. Raw held/touch labels are never changed.
        supported_gap=(last is not None and bracket_close and common_support and
                       norm(xyz-xyz[0]).max()<=.012)
        if last and safe_close:
            target_cover=gap_target.copy()
            # A brief contact gap during seating needs both geometry and independent contact.
            # Apply the same two-frame bound, never bridge unsupported travel.
            for lo,hi in blocks(~gap_target):
                if hi-lo<=2 and hi<len(gap) and (lo==0 or gap_target[lo-1]):
                    near=gap[lo:hi]
                    anchor_left=gap[lo-1] if lo else last
                    anchor_right=gap[hi]
                    p=pos(near,'pos')
                    if all(z['touch'] for z in near) and all(
                        norm(p-np.asarray(v['pos'])).max()<=.012 for v in (anchor_left,anchor_right)
                    ):
                        target_cover[lo:hi]=True
            support_transition=bool(target_cover.all() and gap_target.any() and vertical_fall<.02 and
                                    (following is not None or target_suffix(samples,e)))
        else:
            support_transition=False
        unsupported_fall=bool(len(gap)>=3 and not any(z['support'] for z in gap) and vertical_fall>=.02)
        separated_loss=bool(len(gap)>=3 and last and not any(z['support'] or z['touch'] for z in gap)
                       and norm(rel[-1]-rel[0])>=.03 and norm(xyz[-1]-xyz[0])>=.02)
        if original:
            kind='original_bilateral_bridged'
        elif support_transition:
            kind='target_supported_settling'
        elif supported_gap:
            kind='brief_bracketed_support_interruption'
        elif unsupported_fall or separated_loss:
            kind='confirmed_unsupported_fall_or_loss'
        else:
            kind='insufficient_support_or_grip_evidence'
        stats.append(dict(start=i,end=j,frames=len(gap),classification=kind,
                          support_frames=sum(bool(z['support']) for z in gap),goal_support_frames=int(gap_target.sum()),
                          contact_frames=sum(z['touch'] for z in gap),goal_frames=sum(z['target_predicate'] for z in gap),
                          fall_mm=vertical_fall*1000,object_range_mm=float(norm(xyz-xyz[0]).max())*1000,
                          relative_pad_range_mm=float(norm(rel-rel[0]).max())*1000,
                          width_range_mm=float(np.ptp(width))*1000,bilateral_brackets=bool(last and following),
                          support_bodies=sorted(set.union(*support_sets))))
    return stats


SUPPORTED={'original_bilateral_bridged','target_supported_settling','brief_bracketed_support_interruption'}


def assess_place(o,ev):
    s,e=o['start'],o['end']
    deadline=o['event']['command']
    if deadline is None:
        deadline=e
    samples=ev['frames'][o['object']]
    gaps=physical_gaps(samples,s,deadline)
    has_support_goal=any(target_suffix(samples,t) for t in range(max(deadline+2,2),min(e+8,max(samples))+1))
    matches=[g for g in ev['goal_defs'] if len(g)>1 and g[1]==o['object']]
    first_goal=next((t for t in range(s,e+1) if samples[t]['target_predicate']),None)
    own_not_global=sum(z['target_predicate'] and not z['all_predicates'] for t,z in samples.items() if s<=t<=e)
    has_release=o['event']['event']=='RELEASE_COMPLETE'
    true_release=(not has_release or all(not samples[t]['held'] and not samples[t]['touch'] for t in range(e-2,e+1)))
    if not true_release:
        category='raw_release_contact_conflict'
    elif not o['event'].get('goal_verified') and has_release:
        category='local_goal_not_confirmed_under_v1'
    elif any(g['classification']=='confirmed_unsupported_fall_or_loss' for g in gaps):
        category='confirmed_unsupported_fall_or_loss'
    elif has_release and not has_support_goal:
        category='local_predicate_without_confirmed_named_support'
    elif all(g['classification'] in SUPPORTED for g in gaps):
        category=('normal_support_at_named_goal' if any(g['classification']=='target_supported_settling' for g in gaps)
                  else 'brief_support_contact_interruption')
    else:
        category='insufficient_support_or_grip_evidence'
    # The stove switch is constrained to its fixture. A verified native switch
    # transition under real gripper contact is not a carried-object interval.
    if matches and all(g[0] in ('turnon','open','close','turnoff') for g in matches) and has_release and true_release and (
            first_goal is not None and first_goal>s and any(samples[t]['touch'] for t in range(first_goal-1,first_goal+1))
            and samples[e]['target_predicate'] and samples[s]['held']
            and norm(pos([samples[t] for t in range(s,e+1)],'pos')-np.asarray(samples[s]['pos'])).max()<=.012):
        category='verified_fixed_fixture_manipulation'
    qualified=category in {'normal_support_at_named_goal','brief_support_contact_interruption','verified_fixed_fixture_manipulation'}
    return dict(qualified=qualified,category=category,scope_matches=matches,local_goal_before_release=first_goal,
                local_true_global_false_frames=own_not_global,target_support_observed_at_release=has_support_goal,
                release_contact_confirmed=true_release,gaps=gaps)


def assess_book(row,ops,ev):
    name='black_book_1'
    samples=ev['frames'][name]
    e=row['frames']-1
    final=samples[e]
    signs=[samples[t]['command_before'] for t in sorted(samples) if t>0]
    close=final['command_before']>0
    end_held=all(samples[t]['held'] for t in range(e-2,e+1))
    first=next((t for t in range(3,e+1) if samples[t]['target_predicate']),None)
    last_pos_false=max((t for t in range(e) if not samples[t]['target_predicate']),default=-1)
    final_entry=last_pos_false+1
    pick=next((o for o in ops if o['operation']=='PICK' and o['object']==name and o['basis']=='stable_grip_without_lift_gate'
               and o['quality']=='successful_operation'),None)
    s=pick['end'] if pick else None
    gaps=physical_gaps(samples,s,e) if pick else []
    scope_good=bool(ev['archive_terminal_positive'] and ev['terminal_verified_success'] and final['target_predicate'])
    aim_support=target_suffix(samples,e)
    arrival_held=(s is not None and final_entry>s and all(samples[t]['held'] for t in
                  range(max(s,final_entry-2),final_entry+1)))
    has_non_goal_drop=any(g['classification']=='confirmed_unsupported_fall_or_loss' for g in gaps)
    path_basic=pick is not None and close and scope_good and all(signs[t-1]>0 for t in range(s+1,e+1))
    verified_gaps=all(g['classification'] in SUPPORTED for g in gaps)
    if not close:
        result='OPEN_final_contact_still_present' if final['touch'] else 'OPEN_final_no_hand_contact'
    elif not scope_good:
        result='unverified_native_terminal'
    elif end_held:
        result='GOAL_COMPLETE_HELD'
    elif aim_support:
        result='GOAL_COMPLETE_TARGET_SUPPORTED'
    elif arrival_held and all(samples[t]['target_predicate'] for t in range(final_entry,e+1)):
        result='held_at_verified_entry_but_terminal_support_unverified'
    else:
        result='goal_predicate_without_verified_load_or_terminal_hold'
    approved=bool(path_basic and verified_gaps and (end_held or aim_support) and not has_non_goal_drop)
    accepted_mode=('held_at_archive_terminal' if end_held else 'target_supported_at_archive_terminal') if approved else None
    verified_arrival=None
    if path_basic and not end_held and final_entry>s and not approved:
        for t in range(max(s+16,final_entry+2),e):
            if all(samples[k]['held'] and samples[k]['all_predicates'] for k in range(t-2,t+1)):
                prefix=physical_gaps(samples,s,t)
                if all(g['classification'] in SUPPORTED for g in prefix):
                    verified_arrival=t
                    accepted_mode='observed_held_native_goal_prefix'
                    break
    return dict(row=row['row'],task=9,episode=row['episode'],final_action_raw=final['command_before'],
                final_command='CLOSE' if close else 'OPEN',actual_finger_width_mm=1000*final['width'],
                final_held=final['held'],last3_bilateral_held=end_held,final_gripper_target_touch=final['touch'],
                final_destination_geom_contact=final['destination_contact'],
                final_destination_load_contact=final['target_support'],final_support_contacts=final['support'],
                native_predicate_def=ev['goal_defs'],native_predicate_value=final['target_predicate'],
                archived_success=ev['archive_terminal_positive'],restored_native_success=ev['terminal_verified_success'],
                first_goal_frame=first,final_contiguous_goal_entry=final_entry,held_at_final_goal_entry=arrival_held,
                real_final_open=not close,stable_target_support=aim_support,terminal_category=result,
                original_drop_events=[o['event']['t'] for o in ops if o['basis']=='DROP'],
                post_pick_physically_admissible=bool(approved or verified_arrival is not None),
                accepted_goal_mode=accepted_mode,verified_held_arrival_end=verified_arrival,
                has_unverified_continuity=not verified_gaps,
                interval_start=s,interval_end=e,gaps=gaps)


def as_window(o,t,data,physical_events):
    a,q,arm,xyz,held,touch,names=data
    state,future=window_tags(o,t,t+16,arm,xyz,held,touch,names,a,physical_events)
    b=next((tag for tag in PRIORITY if tag in state or tag in future),'Other')
    return dict(row=o['row'],task=o['task'],episode=o['episode'],t=t,length=16,bucket=b,
                start_mask=sum(BITS[x] for x in state),future_mask=sum(BITS[x] for x in future),
                pool='expert',source='expert',object=o['object'],operation_id=o['id'],
                context=None,fork_hash=None,stop_event=None,eligible_in_normal_candidate=True,
                oracle_tail_engineering_ready=False)


def frame_gate(r,o,ts):
    s,e=o['start'],o['end']
    with h5py.File(r['path'],'r') as f:
        cam=read_episode(r,f)
        a,q,arm,xyz,held,touch=(f[k][:] for k in ('actions','proprio','arm_xyz','objects','held','touched'))
        names=f['names'].asstr()[:].tolist()
        uv,valid=project_expanded(arm,*cam)
        _,key=project_expanded(pad_positions(q),*cam)
        bounds=f['frame_ok'][:]
        good=[]
        for t in ts:
            reasons=[]
            if not s<=t<=e-16: reasons.append('crossed_operation_time_boundary')
            elif not (bounds[t:t+17].all() and np.isfinite(a[t:t+16]).all()): reasons.append('state_action_alignment')
            if not valid[s:e+1].all(): reasons.append('raw_operation_coordinate_range')
            if not key[t].all():reasons.append('current_keypoints_coordinate_range')
            good.append((t,reasons))
        return good,(a,q,arm,xyz,held,touch,names),uv[s:e+1],bool(valid[s:e+1].all())


def main(out):
    sources={r['row']:r for r in lines(RESYNC/'expert_sources.jsonl')}
    evidence={e['row']:e | {'frames': {obj:{int(t):x for t,x in f.items()} for obj,f in e['frames'].items()}}
              for e in lines(out/'physical_evidence.jsonl')}
    ops={o['id']:o for o in lines(V1/'operations.jsonl')}
    ex_ops=defaultdict(list)
    for o in ops.values():
        if o['source']=='expert':ex_ops[o['row']].append(o)
    events={r['row']:r['events'] for r in lines(V1/'episodes.jsonl') if r['source']=='expert'}
    from v2_event_final_index import stream
    removed=[r for r in csv_read(V1/'resync_77334_window_diff.csv') if r['status']=='removed']
    assert len(removed)==7074
    rejects={(int(w['row']),int(w['t'])):w for w in removed}
    audit={}
    for w in stream(V1/'windows.csv.gz'):
        if w['source']=='expert' and (int(w['row']),int(w['t'])) in rejects and int(w['valid_length'])==16 and not ops[w['operation_id']].get('auxiliary'):
            audit[int(w['row']),int(w['t'])]=w
    assert len(audit)==len(rejects)
    recovered={};revise=[];phys_decisions={};books=[];book_diff=[]
    grouped=defaultdict(list)
    for key,w in audit.items():
        grouped[w['operation_id']].append(key[1])
    path_extra={}
    old_windows={(w['row'],w['t']):w for w in lines(V1/'expert_16_index.jsonl.gz')}
    old_cf=list(lines(V1/'cf_16_index.jsonl.gz'))
    assert len(old_windows)==70260 and len(old_cf)==66427
    for oid,ts in sorted(grouped.items()):
        o=ops[oid]
        rid=o['row']
        if 'held_continuity_unverified' in o['reasons']:
            proof=assess_place(o,evidence[rid])
            phys_decisions[oid]=proof
        else:
            proof=dict(qualified=False,category='explicit_grip_ambiguity_or_other_v1_gate',gaps=[])
        fchecked=None
        if proof['qualified']:
            fchecked,data,uv,path_valid=frame_gate(sources[rid],o,ts)
        gates=dict(fchecked or [])
        for t in sorted(ts):
            base=rejects[rid,t]
            gate=gates.get(t,[])
            accepted=proof['qualified'] and not gate
            overlap=[g for g in proof['gaps'] if max(t,g['start'])<=min(t+16,g['end'])]
            revive=dict(base,operation_id=oid,review=proof['category'],recovered=accepted,
                        frame_gate=';'.join(gate) if proof['qualified'] else 'physical_review_not_qualified',
                        gap_classes_in_window=';'.join(sorted({g['classification'] for g in overlap})),
                        operational_gap_count=len(proof['gaps']),
                        named_support_at_release=proof.get('target_support_observed_at_release'),
                        local_true_global_false_frames=proof.get('local_true_global_false_frames',0))
            revise.append(revive)
            if accepted:
                recovered[rid,t]=as_window(o,t,data,events[rid])
        if any((rid,t) in recovered for t in ts):
            o['quality']='successful_operation'
            o['prescription_review']=proof['category']
    for rid,r in sources.items():
        if r['task']!=9:continue
        proof=assess_book(r,ex_ops[rid],evidence[rid])
        current=[w for (i,t),w in old_windows.items() if i==rid]
        old_place=sum(ops[w['operation_id']]['operation']=='PLACE' for w in current)
        mode=proof['accepted_goal_mode']
        if mode in ('target_supported_at_archive_terminal','observed_held_native_goal_prefix'):
            s,e=proof['interval_start'],proof['interval_end']
            if mode=='observed_held_native_goal_prefix':
                e=proof['verified_held_arrival_end']
            new_id=f'{rid}:goal-v1.1'
            o=dict(row=rid,task=9,episode=r['episode'],source='expert',id=new_id,object='black_book_1',
                   operation='PLACE',terminal='CLOSE',quality='successful_operation',
                   basis=mode,
                   event=dict(event='GOAL_COMPLETE_TARGET_SUPPORTED' if mode=='target_supported_at_archive_terminal'
                              else 'GOAL_COMPLETE_HELD',t=e,object='black_book_1'),start=s,end=e,
                   after_release=False,coordinate_contract='v2-event-expanded')
            checks,data,uv,path_valid=frame_gate(r,o,range(s,e-15))
            wins=[]
            for t,gates in checks:
                prior=old_windows.get((rid,t))
                book_diff.append(dict(row=rid,episode=r['episode'],t=t,accepted=not gates,
                                      previous_operation_id=prior['operation_id'] if prior else None,
                                      new_operation_id=new_id,reason=';'.join(gates) or o['basis']))
                if not gates:
                    w=as_window(o,t,data,events[rid])
                    recovered[rid,t]=w
                    wins.append(w)
            if wins:
                o['path']=tokens(uv)['uv']
                o['path_valid']=path_valid
                path_extra[new_id]=uv.tolist()
                ops[new_id]=o
        merged={w['t']:w for w in current} | {t:w for (i,t),w in recovered.items() if i==rid}
        proof.update(previous_complete_windows=len(current),previous_place_windows=old_place,
                     final_complete_windows=len(merged),
                     final_place_windows=sum(ops[w['operation_id']]['operation']=='PLACE' for w in merged.values()),
                     final_place_terminal='CLOSE' if any(ops[w['operation_id']]['operation']=='PLACE' for w in merged.values()) else None)
        books.append(proof)
    assert len(books)==39 and sum(b['final_command']=='CLOSE' for b in books)==38
    assert sum(b['terminal_category']=='GOAL_COMPLETE_HELD' for b in books)==6
    write(out/'window_7074_disposition.csv',revise)
    write(out/'task9_39_terminal_audit.csv',[{k:v for k,v in b.items() if k!='gaps'} for b in books])
    write(out/'task9_supported_window_delta.csv',book_diff)
    with (out/'continuity_operation_evidence.jsonl').open('w') as f:
        for k,v in phys_decisions.items():dump(f,dict(operation_id=k,**v))
        for v in books:dump(f,v)
    expert=list((old_windows|recovered).values())
    keep=defaultdict(list)
    for w in expert:
        keep[w['operation_id']].append(w)
    paths={r['operation_id']:r['raw_dense'] for r in lines(V1/'paths.jsonl.gz') if r['operation_id'] in keep}|path_extra
    assert paths.keys()==keep.keys()
    with gzip.open(out/'expert_operations_raw.jsonl.gz','wt',compresslevel=3) as dest:
        for oid in sorted(keep):
            o=ops[oid]
            fields=('id','row','source','task','episode','object','operation','terminal','start','end','path',
                    'coordinate_contract','quality','basis','event')
            dump(dest,{k:o[k] for k in fields} | {'prescription_review':o.get('prescription_review'),
                         'raw_dense':paths[oid]})
    bucket=Counter()
    for w in old_cf:
        o=ops[w['operation_id']]
        if o['quality']=='successful_operation':
            label='A_interaction'
        elif o['quality']=='valid_motion' and o['basis']=='continuous_local_hold':
            assert o['object'] and o['motion_stratum']=='held'
            label='B_held'
        else:
            assert o['quality']=='valid_motion' and o['basis']=='free_space_motion'
            label='B_free'
        w['cf_category']=label
        bucket[label]+=1
    for name,candidates in (('expert',expert),('cf',old_cf)):
        with gzip.open(out/f'{name}_16_index.jsonl.gz','wt',compresslevel=3) as dest:
            for w in sorted(candidates,key=lambda w:(w['row'],w['t'])):
                assert w['length']==16
                o=ops[w['operation_id']]
                dump(dest,w | {'episode':o['episode'],'operation':o['operation'],'terminal':o['terminal']})
    covered=defaultdict(Counter); active_ops=defaultdict(set);cf_group=defaultdict(list)
    for stage,data in (('v1',old_windows.values()),('v1.1',expert)):
        for w in data:
            o=ops[w['operation_id']]
            label=o['task'],o['object'] or '',o['operation'],o['terminal']
            covered[label][stage]+=1
            active_ops[label,stage].add(o['id'])
    write(out/'expert_focus_coverage.csv',[dict(task=k[0],object=k[1],operation=k[2],terminal=k[3],
        prior_w=c['v1'],final_w=c['v1.1'],delta=c['v1.1']-c['v1'],prior_ops=len(active_ops[k,'v1']),
        final_ops=len(active_ops[k,'v1.1'])) for k,c in sorted(covered.items())])
    for w in old_cf:cf_group[w['cf_category']].append(w)
    write(out/'cf_categories.csv',[dict(category=k,windows=len(v),episode_count=len({w['row'] for w in v}),
        operation_count=len({w['operation_id'] for w in v}),
        fork_count=len({(w['task'],w['context'],w['fork_hash']) for w in v}),pool_share=len(v)/len(old_cf))
        for k,v in sorted(cf_group.items())])
    summary=dict(expert=len(expert),cf=len(old_cf),expert_episodes=len({w['row'] for w in expert}),
        old_expert=len(old_windows),recovered_7074=sum(x['recovered'] for x in revise),
        added_task9_windows=sum(not x['previous_operation_id'] and x['accepted'] for x in book_diff),
        relabelled_task9_windows=sum(bool(x['previous_operation_id']) and x['accepted'] for x in book_diff),
        removed_groups={k:dict(v) for k,v in group_counts(revise).items()},
        book_terminal=Counter(b['terminal_category'] for b in books),
        book_recovery_modes=Counter(b['accepted_goal_mode'] or 'none' for b in books),
        book_place_windows_prior=sum(b['previous_place_windows'] for b in books),
        book_place_windows_final=sum(b['final_place_windows'] for b in books))
    assert summary['added_task9_windows']+summary['recovered_7074']+70260==summary['expert']
    (out/'review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')


def group_counts(rows):
    result=defaultdict(Counter)
    for r in rows:
        result[r['review']]['windows']+=1
        result[r['review']]['recovered']+=bool(r['recovered'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
