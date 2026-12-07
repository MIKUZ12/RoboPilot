"""Rebuild Expert-only V2-Event candidates from synchronized observation files."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

from v2_canonical_resync import digest, records
from v2_event_data import ADMIT, OLD, stream_index
from wan_v2_event_contract import RESYNC_OBSERVATION, load_window
from wan_v2_train_geometry import INDEX


PHASE1=INDEX.parents[1]/'v2-event-phase1-A7XBkIfD'
VERSION='Canonical-Resync Expert v1'
TYPES={'Pick':'PICK','Place':'PLACE','Free Motion':'MOVE','Recovery':'RECOVERY'}


def read(path):
    return json.loads(path.read_text())


def json_lines(path):
    with path.open() as f:
        yield from map(json.loads,f)


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def indexed(out):
    old=defaultdict(list)
    for op in json_lines(OLD):
        if op['source']=='expert':
            old[op['row']].append(op)
    jobs, manifests = [], {}
    pilot=read(out/'pilot_complete.json')
    assert pilot['status']=='passed'
    for idx,legacy in records():
        artifact=out/'expert'/f'{legacy["task"]}_{legacy["episode"]}.json'
        sidecar=read(artifact)
        rec=sidecar['record']
        assert rec['row']==idx and rec['frames']==legacy['frames']
        assert rec['historical_sha256']==legacy['sha256']
        assert rec['observation_contract']==RESYNC_OBSERVATION
        assert digest(rec['path'])==rec['sha256']
        jobs.append((idx,rec | dict(windows=[[t] for t in range(rec['valid_windows'])]),
                     old[idx],sidecar['native'],legacy))
        manifests[idx]=sidecar
    assert len(manifests)==442
    with ThreadPoolExecutor(8) as pool:
        stream_index(out,pool,jobs)
    return manifests


def summarize(out,manifests):
    phase1=[o for o in json_lines(PHASE1/'operations.jsonl') if o['source']=='expert']
    ops=list(json_lines(out/'operations.jsonl'))
    assert all(op['source']=='expert' and op['observation_contract']==RESYNC_OBSERVATION for op in ops)
    baseline=defaultdict(Counter)
    phase1_starts=set()
    for op in phase1:
        c=baseline[op['task'],op['object'] or '',op['operation']]
        c['phase1_operations']+=bool(op['full_windows'])
        c['phase1_windows']+=len(op['full_windows'])
        phase1_starts.update((op['row'],win[0]) for win in op['full_windows'])
    for op in json_lines(OLD):
        if op['source']=='expert':
            c=baseline[op['task'],op['target'] or '',TYPES[op['operation']]]
            c['v2_operations']+=1
            c['v2_windows']+=len(op['starts'])
    by_ep=defaultdict(list)
    full={}
    full_count=0
    tail_lengths=Counter()
    sample_index_fields=('id','row','source','task','episode','start','end','operation','object','terminal',
                         'quality','basis','path','coordinate_contract','observation_contract')
    with gzip.open(out/'full16_candidate_index.jsonl.gz','wt') as dst, \
            gzip.open(out/'tails_quarantined.jsonl.gz','wt') as tail, (out/'recovery_only.jsonl').open('w') as recovery:
        for op in ops:
            if not op.get('auxiliary'):
                by_ep[op['row']].append(op)
            c=baseline[op['task'],op['object'] or '',op['operation']]
            c['resync_candidate_operations']+=1
            c['resync_complete_operations']+=bool(op['full_windows'])
            c['resync_complete_windows']+=len(op['full_windows'])
            c['event_success_operations']+=op['quality']=='successful_operation'
            sample={key:op[key] for key in sample_index_fields}
            if op['full_windows']:
                assert op['quality'] in ADMIT and op['path'] and op['real_steps']>=16 and not op.get('auxiliary')
                for t,*_ in op['full_windows']:
                    assert op['start']<=t<t+16<=op['end']
                    assert (op['row'],t) not in full
                    full[op['row'],t]=op
                full_count+=len(op['full_windows'])
                dst.write(json.dumps(sample|{'windows':op['full_windows']})+'\n')
            if any(op['tail_candidates'].values()):
                tail.write(json.dumps(sample|{'tails':op['tail_candidates'],'admitted':False})+'\n')
                for dur,entries in op['tail_candidates'].items():
                    assert all(t+int(dur)==op['end'] for t,*_ in entries)
                    tail_lengths[dur]+=len(entries)
                    c[f'resync_tail{dur}']+=len(entries)
            if op['quality']=='verified_recovery':
                recovery.write(json.dumps(sample|{'admitted':False})+'\n')
    with (PHASE1/'old_canonical_rejections.csv').open() as f:
        rejected_old={ (int(r['row']),int(r['t'])):r for r in csv.DictReader(f) }
    assert len(rejected_old)==18423
    by_row_data={r['row']:r for r in json_lines(out/'episode_audit.jsonl')}
    assert len(by_row_data)==442
    origins={(ep['row'],op['start']):op['terminal'] for ep in by_row_data.values() for op in ep['old_spans']}
    rows=[]
    failure=Counter()
    expected=set()
    with (out/'old_canonical_rejections.csv').open() as f:
        for r in csv.DictReader(f):
            i,t=int(r['row']),int(r['t'])
            ref=rejected_old[i,t]
            assert (i,t) not in expected
            expected.add((i,t))
            assert all(ref[key]==r[key] for key in ('task','episode','object','operation','old_start','violating_frames','reason'))
            synced=r['restored']=='True'
            new=full.get((i,t))
            terminal=origins[i,int(r['old_start'])]
            same_object=new is not None and (new['object'] or '')==r['object']
            same_op=new is not None and new['operation']==TYPES[r['operation']] and new['terminal']==terminal
            covering=next((o for o in by_ep[i] if o['start']<=t<o['end']),None)
            if new:
                disposition='candidate_same_intent' if same_object and same_op else 'candidate_new_intent'
                assert synced and covering is new
            elif not synced:
                disposition='failed_resync'
            elif covering is None or t+16>covering['end']:
                disposition='crosses_new_operation_boundary'
            elif covering['quality'] not in ADMIT:
                disposition=f"operation_quality_{covering['quality']}"
            elif not covering['path']:
                disposition=covering['path_gate']
            else:
                disposition='missing_from_candidate_pool'
            assert disposition!='missing_from_candidate_pool'
            failure[disposition]+=1
            c=baseline[int(r['task']),r['object'],TYPES[r['operation']]]
            c['historical_rejected_windows']+=1
            c['rejected_now_synchronized']+=synced
            c['restored_full_same_start']+=new is not None
            c['restored_full_same_intent']+=bool(same_op and same_object)
            rows.append(dict(task=int(r['task']),episode=int(r['episode']),row=i,t=t,object=r['object'],
                             operation=r['operation'],original_terminal=terminal,old_reason=r['reason'],
                             former_bad_frames=r['violating_frames'],new_sync_17=synced,disposition=disposition,
                             candidate_op_id=new['id'] if new else '',current_owner_id=covering['id'] if covering else '',
                             candidate_object=new['object'] if new else None,
                             candidate_terminal=new['terminal'] if new else None))
    assert expected==set(rejected_old)
    assert full_count==len(full)
    write_csv(out/'legacy_18423_recovery.csv',rows)
    focus_fields=('v2_operations','v2_windows','phase1_operations','phase1_windows',
                  'resync_candidate_operations','resync_complete_operations','resync_complete_windows',
                  'event_success_operations','resync_tail4','resync_tail8','resync_tail12',
                  'historical_rejected_windows','rejected_now_synchronized','restored_full_same_start',
                  'restored_full_same_intent')
    counts=[dict(task=k[0],object=k[1],operation=k[2],**{f:c[f] for f in focus_fields})
            for k,c in sorted(baseline.items())]
    write_csv(out/'expert_coverage_by_task_object_operation.csv',counts)
    by_task=defaultdict(Counter)
    for r in counts:
        by_task[r['task']].update({k:r[k] for k in focus_fields})
    write_csv(out/'expert_coverage_by_task.csv',[dict(task=t,**{f:c[f] for f in focus_fields}) for t,c in sorted(by_task.items())])
    changes=Counter()
    by_task_audit=defaultdict(Counter)
    with (out/'expert_sources.jsonl').open('w') as source,(out/'expert_native.jsonl').open('w') as native:
        for idx,item in sorted(manifests.items()):
            c=item['audit']
            for field in ('frames','transitions','held_changes','touch_changes','mask_changed_frames','site_active_frames'):
                changes[field]+=c[field]
                by_task_audit[c['task']][field]+=c[field]
            changes['native_positive_terminal']+=item['native']['terminal_verified_success']
            by_task_audit[c['task']]['episodes']+=1
            by_task_audit[c['task']]['native_positive_terminal']+=item['native']['terminal_verified_success']
            for key in ('max_raw_joint_difference_rad','max_state_eef_difference_mm','fk_pad_error_px_max'):
                changes[key]=max(changes[key],c[key])
                by_task_audit[c['task']][key]=max(by_task_audit[c['task']][key],c[key])
            source.write(json.dumps(item['record'])+'\n')
            native.write(json.dumps(item['native'])+'\n')
    write_csv(out/'expert_state_and_contact_validation.csv',[dict(task=t,**dict(c)) for t,c in sorted(by_task_audit.items())])
    event_totals=defaultdict(Counter)
    for r in by_row_data.values():
        for e in r['events']:
            event_totals[r['task']][e['event']]+=1
    write_csv(out/'expert_recomputed_events_by_task.csv',[dict(task=t,**dict(c)) for t,c in sorted(event_totals.items())])
    verified_trigger_windows=sum(r['new_sync_17'] for r in rows)
    complete_restored=failure['candidate_same_intent']+failure['candidate_new_intent']
    # Reopen each operation family from the actual new sampler, including a tail fixture.
    audit_windows=[]
    seen=set()
    for o in ops:
        if o['full_windows'] and (o['task'],o['operation']) not in seen:
            seen.add((o['task'],o['operation']))
            rec=manifests[o['row']]['record']
            t=o['full_windows'][0][0]
            with h5py.File(rec['path'],'r') as f:
                views,cond,a,_,_=load_window(rec,o,t,16)
                assert all(np.array_equal(v,f[key][t:t+17]) for v,key in zip(views,('agentview_rgb','eye_in_hand_rgb'),strict=True))
                assert np.array_equal(a,f['actions'][t:t+16])
                assert cond[0].shape==(32,6)
                audit_windows.append(dict(operation=o['id'],t=t,length=16))
                for l,candidates in o['tail_candidates'].items():
                    if candidates:
                        length=int(l)
                        t=candidates[0][0]
                        views,_,a,arm,obj=load_window(rec,o,t,length)
                        assert t+length==o['end'] and len(views[0])==len(arm)==len(obj)==length+1 and len(a)==length
                        audit_windows.append(dict(operation=o['id'],t=t,length=length))
    stats=dict(version=VERSION,legacy_rejected=18423,verified_trigger_windows=verified_trigger_windows,
               recovered_full_complete=complete_restored,recovered_same_intent=failure['candidate_same_intent'],
               recovery_disposition=dict(failure),episodes=442,ops_with_full=sum(bool(o['full_windows']) for o in ops),
               operation_count=len(ops),full16=full_count,phase1_full16=len(phase1_starts),
               gains_vs_phase1=len(set(full)-phase1_starts),losses_vs_phase1=len(phase1_starts-set(full)),
               tail_candidates=dict(tail_lengths),tail_enabled=0,changes=dict(changes),
               goals_held_book=sum(o['task']==9 and o['basis']=='verified_terminal_goal_while_still_held' for o in ops),
               audited_dataset_windows=audit_windows,
               sample_task_rows=[r for r in counts if (r['task'],r['object'],r['operation']) in
                                 ((0,'moka_pot_1','PICK'),(7,'white_yellow_mug_1','PLACE'),(9,'black_book_1','PLACE'))])
    (out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    return stats


def main(out):
    manifests=indexed(out)
    print(json.dumps(summarize(out,manifests),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
