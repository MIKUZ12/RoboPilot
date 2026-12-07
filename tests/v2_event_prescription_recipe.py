"""Create the frozen V2 data recipes and validate the Raw CF anchors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from v2_canonical_resync import digest
from v2_event_final_build import dump, lines
from v2_event_final_index import write
from v2_event_final_paths import augment, norm, protect
from v2_event_data import start_fingerprint
from v2_event_prescription_physics import RESYNC, V1
from v2_event_prescription_review import csv_read
from v2_event_prescription_sampler import A_SKETCH, B_SKETCH, CF_CLASSES, CF_SEQUENCE, WEIGHTS
from wan_v2_event_contract import condition_path, in_bounds


def augment_operation(job):
    op,row,events=job
    s,e=op['start'],op['end']
    raw=np.asarray(op['raw_dense'])
    assert len(raw)==e-s+1 and np.allclose(condition_path(op['path'],spatial_samples=True)[:,:2],
                                          condition_path(raw)[:,:2],atol=1e-6,rtol=0)
    with h5py.File(row['path'],'r') as f:
        sl=slice(s,e+1)
        arm=f['arm_xyz'][sl];a=f['actions'][s:e]
        names=list(f['names'].asstr()[:])
        if op['object'] in names:
            i=names.index(op['object'])
            held=f['held'][sl,i]
            distance=norm(f['objects'][sl,i]-arm)
        else:
            held=np.zeros(len(raw),bool);distance=np.full(len(raw),np.inf)
    end_event=op.get('event') or {}
    protection_events=events
    if end_event.get('event') in ('GOAL_COMPLETE_HELD','GOAL_COMPLETE_TARGET_SUPPORTED'):
        protection_events=[*events,end_event | {'event':'GOAL_COMPLETE_HELD'}]
    protected,limit=protect(raw,arm,a,distance,protection_events,s,e,op['operation'],held)
    base=condition_path(raw)
    failures=[]
    for seed in range(8):
        new,res,metrics=augment(raw,limit,[173,op['row'],s,e,seed,2],2,base)
        if min(metrics['peak_px'],metrics['model_peak_px'])<1.:
            failures.append(metrics['reason'] or 'below_1px');continue
        p=res[:,:2]*127
        p[[0,-1]]=raw[[0,-1]]
        assert np.array_equal(new[protected],raw[protected])
        assert in_bounds(new).all() and in_bounds(p).all()
        assert max(metrics['peak_px'],metrics['model_peak_px'])<=2.+1e-6
        return dict(operation_id=op['id'],eligible=True,path=p.tolist(),raw_support='verified_original_raw_path',
                    tokens=condition_path(p,spatial_samples=True).tolist(),dense=new.tolist(),
                    attempts=seed+1,rejections=failures,metrics=metrics)
    return dict(operation_id=op['id'],eligible=False,attempts=8,rejections=failures)


def path_bank(out,episodes,expert):
    operations=list(lines(out/'expert_operations_raw.jsonl.gz'))
    assert {o['id'] for o in operations}=={w['operation_id'] for w in expert}
    result=[]
    with gzip.open(out/'expert_very_light_bank.jsonl.gz','wt',compresslevel=3) as f,ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(augment_operation,[(o,episodes[o['row']],episodes[o['row']]['events']) for o in operations]):
            dump(f,r)
            result.append(r)
    eligible={r['operation_id'] for r in result if r['eligible']}
    summary=dict(operations=len(operations),eligible_operations=len(eligible),eligible_windows=sum(
                 w['operation_id'] in eligible for w in expert),all_expert_windows=len(expert),
                 dense_actual_min_max=[min(r['metrics']['peak_px'] for r in result if r['eligible']),
                                       max(r['metrics']['peak_px'] for r in result if r['eligible'])],
                 model_actual_min_max=[min(r['metrics']['model_peak_px'] for r in result if r['eligible']),
                                       max(r['metrics']['model_peak_px'] for r in result if r['eligible'])])
    (out/'path_1_2px_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


def recheck_pairs(out,rows,cf):
    anchors={(w['operation_id'],w['t']) for w in cf}
    ops={o['id']:o for o in lines(V1/'operations.jsonl') if o['source']=='cf'}
    previous=[r for r in csv_read(V1/'quality_cf_pairs.csv') if r['history_62']=='True']
    assert len(previous)==62
    cache={}
    def load(o):
        rid=o['row']
        if rid not in cache:
            row=rows[rid]
            assert row['source']=='cf' and digest(row['path'])==row['sha256']
            with h5py.File(row['path'],'r') as f:
                provenance=json.loads(f.attrs['provenance'])
                assert provenance['source']=='cf' and provenance['episode']==o['episode']
                cache[rid]=(start_fingerprint(f),f['arm_xyz'][:17],f['arm_uv'][:17])
        return cache[rid]
    audited=[]
    for p in previous:
        a,b=ops[p['a']],ops[p['b']]
        for k in ('fork_hash','task','context'):
            assert a[k]==b[k]
        ha,xa,ua=load(a)
        hb,xb,ub=load(b)
        assert ha==hb==p['fingerprint']
        dp=float(norm(xa-xb).max())
        du=float(norm(ua-ub).max())
        end=float(norm(np.subtract(a['path'][-1],b['path'][-1])))
        both=(a['id'],0) in anchors and (b['id'],0) in anchors
        retained=both and dp>=.035 and du>=6
        audited.append(dict(task=a['task'],context=a['context'],fork_hash=a['fork_hash'],fingerprint=ha,
                            a_id=a['id'],b_id=b['id'],a_row=a['row'],b_row=b['row'],physical_t=0,
                            raw_path_dist_m=dp,raw_path_dist_px=du,target_end_gap_px=end,
                            independently_eligible=both,retained=retained,
                            conditioned_path_a='raw',conditioned_path_b='raw',extra_experience_count=0))
    assert sum(x['retained'] for x in audited)==62
    write(out/'cf_62_raw_pairs_rechecked.csv',audited)


def configs(out):
    common=dict(
        version='V2-Event Phase 1 Final v1.1',
        data_manifest=str(out/'manifest.json'),
        history_immutable={'phase1_final_v1':str(V1/'manifest.json'),'expert_resync_v1':str(RESYNC/'manifest.json')},
        input=dict(architecture='existing Wan-RoboMaster V2',observation='Canonical-Resync Expert v1 / synchronized Canonical CF',
             condition=['Object mask','32 Global Path tokens','Terminal GRIP','Robot State','Current Gripper Geometry'],
             view_size=[128,128],coordinate_range_pixels=[-32,159],
             video_loss='existing weighted Video FM',action_loss='existing Action FM',
             no_change=['gradient isolation','generative Video Prefix K/V','V2 architecture and initialization policy']),
        data=dict(valid_lengths=[16],partial_tail_probability=0.,recovery_probability=0.,reset_probability=0.,
            expert_index=str(out/'expert_16_index.jsonl.gz'),cf_index=str(out/'cf_16_index.jsonl.gz'),
            expert_operations=str(out/'expert_operations_raw.jsonl.gz'),cf_operations=str(V1/'operations.jsonl'),
            clean_path_active=False,expert_raw_fraction=.85,expert_very_light_fraction=.15,
            expert_very_light_bank=str(out/'expert_very_light_bank.jsonl.gz'),expert_very_light_amplitude_range_pixels=[1.,2.],
            cf_raw_fraction=1.,strict_cf_raw_pairs=str(out/'cf_62_raw_pairs_rechecked.csv'),
            pair_explicit_sampling_active=False,
            path_choice='per-sample 85/15 exact across every five full global batches, choose eligible variant after physical draw',
            cf_internal_mode=None),
        sampling=dict(sampler='fixed-source global, weighted event bucket, uniform eligible episode then operation then window',
            events=WEIGHTS,weights_include_raw_window_count=False,unique_episode_per_global_batch=True,
            unique_cf_fork_per_global_batch=True,physical_id=['row','t','valid_length'],
            physical_rng_seed=20261208,curve_rng_seed=20261209),
        budget=dict(optimizer_updates=8000,global_batch_size=64,total_draws=512000),
        evaluation=dict(observation_adapter='ResyncObservationAdapter',
            adapter_script=str(Path(__file__).resolve().parent/'v2_event_final_runtime.py'),
            independent_scenarios=['RH16','Oracle Event-stop'],automatic_evaluation=False,
            boundary_contacts='synchronized 20 Hz; old 25-substep contact summaries independent'),
        status=dict(launch=False,optimizer_updates_executed=0,shared_phase1_recipe_frozen=True))
    for tag,expert,cf,motif in (('exp_a',64,0,A_SKETCH),('exp_b',56,8,B_SKETCH)):
        table=dict(common)
        table['experiment']=tag
        table['sampling']=common['sampling'] | dict(expert_slots=expert,cf_slots=cf,
                                                   exact_expert_light_slots_over_5_batches=list(motif))
        table['data']=common['data'] | dict(cf_internal_mode_required_before_launch=bool(cf),
            cf_internal_comparison_modes=['natural event-first hierarchical','40 A_interaction / 40 B_held / 20 B_free'] if cf else [])
        if cf:
            table['sampling']['cf_targeted_quota_cycle']=list(CF_SEQUENCE)
            table['sampling']['cf_quota_class_order']=list(CF_CLASSES)
        table['status']=common['status'] | dict(cf_internal_choice_pending=bool(cf))
        (out/f'resolved_config_{tag}.yaml').write_text(yaml.safe_dump(table,sort_keys=False,allow_unicode=True))


def main(out):
    expert=list(lines(out/'expert_16_index.jsonl.gz'))
    cf=list(lines(out/'cf_16_index.jsonl.gz'))
    rows={r['row']:r for r in lines(V1/'episodes.jsonl')}
    assert len(rows)==3841
    path_bank(out,rows,expert)
    recheck_pairs(out,rows,cf)
    configs(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
