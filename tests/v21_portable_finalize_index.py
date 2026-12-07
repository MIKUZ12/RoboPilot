"""Enrich the independent candidate index with visual-reviewed and archival-reference variants."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import sqlite3

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from v21_portable_intent_audit import (BASE_DIR, REV, HINGE, KNOB, SUBTEXT, LENS, motion_descriptor,
          object_phrase, path_record, project_expanded, pad_positions, binary_runs, observable_response)
from v2_event_final_build import RESYNC
from v21_pre_audit_motion import lines

DEST={
 (0,'moka_pot_1'):'on the stove',(1,'akita_black_bowl_1'):'in the bottom drawer of the cabinet',
 (2,'white_yellow_mug_1'):'in the microwave',(3,'moka_pot_1'):'on the stove',(3,'moka_pot_2'):'on the stove',
 (4,'alphabet_soup_1'):'in the basket',(4,'cream_cheese_1'):'in the basket',
 (5,'alphabet_soup_1'):'in the basket',(5,'tomato_sauce_1'):'in the basket',
 (6,'cream_cheese_1'):'in the basket',(6,'butter_1'):'in the basket',(7,'porcelain_mug_1'):'on the left plate',
 (7,'white_yellow_mug_1'):'on the right plate',(8,'porcelain_mug_1'):'on the plate',
 (8,'chocolate_pudding_1'):'to the right of the plate',(9,'black_book_1'):'in the back compartment of the caddy'}
KNOB_VISUAL={6,11,12,14,16,24,27,31,32,38,41,43,45,49}


def open_db(out):
    return sqlite3.connect(out/'portable_index.sqlite')


def scan_rgb_knob(r):
    """Screen extra in-task clips by the actual red burner pixels. This is a proposal only."""
    with h5py.File(r['path']) as f:
        # ROI was read from the rendered raw review sheet, in the original 128px image.
        pix=f['agentview_rgb'][:,72:101,91:122].astype(np.int16)
        a=f['actions'][:];q=f['proprio'][:]
    R,G,B=(pix[...,i] for i in range(3))
    score=((R>=80)&(R-G>=40)&(R-B>=40)).sum((1,2))
    on=score>=3
    raw=binary_runs(np.sign(a[:,6]))
    r0=[t for t in range(3,len(q)-2) if not on[t-3:t].any() and on[t:t+3].all()]
    found=[]
    for t in r0:
        k=next(((s,e) for s,e,g in raw if s<t<e and g>0),None)
        if k:
            s,e=k
            resp=observable_response(np.abs(q[:,6:]).sum(1),s,e,1)
            if resp and s<resp['t']<=t:
                found.append(dict(row=r['row'],episode=r['episode'],task=r['task'],first_red_t=t,raw_closed=[s,e],
                         response_t=resp['t'],red_pixels_around=score[t-3:t+3].tolist(),
                         subtask=SUBTEXT,review_status='RGB_indicator_heuristic_unreviewed'))
    return found


def get_geometry(r):
    with h5py.File(r['path']) as f:
        q=f['proprio'][:];a=f['actions'][:]
        cam=f['camera_position'][0,0],f['camera_rotation'][0,0],f['camera_fovy'][0]
    pads=pad_positions(q)
    xyz=pads.mean(1)
    uv,valid=project_expanded(xyz,*cam)
    k=project_expanded(pads,*cam)[1].all(1)
    return q,a,xyz,uv,valid,k


def add_op(db,d):
    db.execute('INSERT INTO operation VALUES(?,?,?,?,?,?,?,?,?)',
          (d['id'],d['row'],d['source'],d['mode'],d['origin'],d['expression'],d['start'],d['end'],json.dumps(d,separators=(',',':'))))


def record_of(row,s,e,geometry,*,mode,expression,intent,src,oid,object_id,**extra):
    q,a,xyz,uv,valid,k=geometry
    d=dict(id=f'{row["row"]}:{src}:{oid}',row=row['row'],source=row['source'],task=row['task'],episode=row['episode'],
      fork=row.get('fork_hash'),start=s,end=e,mode=mode,origin=src,expression=expression,subtask=intent,object=object_id,
      dense_path_valid=bool(valid[s:e+1].all()),status='offline_candidate',
      motion=motion_descriptor(np.abs(q[:,6:]).sum(1),xyz,uv,Rotation.from_rotvec(q[:,3:6]),s,e),**extra)
    if not d['dense_path_valid'] and d['expression']!='SUBTASK':
        d.update(expression='UNKNOWN',subtask=None)
    return d


def apply(out):
    with open_db(out) as db:
        db.execute('CREATE TABLE condition_route(operation_id TEXT, intent_type TEXT, provenance TEXT, PRIMARY KEY(operation_id,intent_type))')
        db.execute('CREATE TABLE complete_window_span(operation_id TEXT, rowid INT, u INT, v INT, scope TEXT)')
        db.execute('CREATE INDEX complete_window_op ON complete_window_span(operation_id)')
        by_row={rid:json.loads(x) for rid,x in db.execute('SELECT id,record FROM episode')}
        old_records=[json.loads(r[0]) for r in db.execute("SELECT record FROM operation WHERE origin='historical'")]
        with sqlite3.connect(f'file:{REV/"operations.sqlite"}?mode=ro',uri=True) as source:
            revisions=[json.loads(r[0]) for r in source.execute('SELECT evidence FROM revision_expert_operation')]
        with sqlite3.connect(f'file:{BASE_DIR/"operations.sqlite"}?mode=ro',uri=True) as source:
            previous_cf=[(mode,json.loads(r)['legacy_id']) for mode,r in source.execute(
                         "SELECT mode,record FROM operation WHERE pool='CF_FULL' AND mode IS NOT NULL")]
        db.execute('CREATE INDEX IF NOT EXISTS historical_source_op ON historical_window(original_op)')
        db.executemany('UPDATE historical_window SET previous_strict_mode=? WHERE original_op=?',previous_cf)
        hinges={x['legacy_id']:x for x in revisions if x.get('motion_subtype')=='verified_fixed_part_interaction'
                and x['disposition']=='recovered' and x['mapped_object'] in HINGE and x['task'] in (1,2)}
        hist=defaultdict(list)
        for d in old_records:
            name=d['object']; mytask=d['task']; dst=DEST.get((mytask,name))
            variant=d
            if d['source']=='expert' and d['legacy_id'] in hinges:
                v=hinges[d['legacy_id']]; name=v['mapped_object']
                variant=d|dict(object=name,expression='BOTH',subtask=HINGE[name],expression_reason='observed_portable_signal_plus_aux_scoped_fixture_confirmation',
                              confirmation_origin='Final_v11_retained_and_mapping_revision_scoped_native_confirmation')
            elif d['source']=='expert' and d['expression']=='BOTH' and d['mode']=='RELEASE':
                variant=d|dict(expression='BOTH' if dst else 'PATH',
                               subtask=f'Place the {object_phrase(name,mytask)} {dst}, then release it.' if dst else None,
                               expression_reason='bound_local_destination_from_original_task')
            elif d['source']=='cf' and d['expression']=='BOTH':
                # No task-specific language for a random fork without verification of the local goal.
                variant=d|dict(expression='PATH',subtask=None,expression_reason='CF_trajectory_condition_no_unverified_language')
            if variant['mode'] is None or not variant['dense_path_valid']:
                variant=variant|dict(expression='UNKNOWN',subtask=None,
                    expression_reason='undetermined_mode_or_dense_projection')
            if variant!=d:
                db.execute('UPDATE operation SET expression=?,record=? WHERE id=?',
                           (variant['expression'],json.dumps(variant,separators=(',',':')),d['id']))
            hist[variant['row']].append(variant)
        db.execute("UPDATE operation SET expression='UNKNOWN' WHERE origin='raw_response_event'")
        for pk,j in db.execute("SELECT _rowid_,record FROM operation WHERE origin='raw_response_event'").fetchall():
            d=json.loads(j)
            d.update(expression='UNKNOWN',expression_reason='independent_grip_response_without_identity_or_success_proof',
                     provisional_modality='PATH_possible_after_review')
            db.execute("UPDATE operation SET record=? WHERE _rowid_=?",(json.dumps(d,separators=(',',':')),pk))
        retry_candidates=[x for r in lines(out/'retry.jsonl.gz') for x in r['data'] if x.get('intent_path')]
        reviewed_knob=json.loads((out/'knob_rgb_review_candidates.json').read_text())
        assert {k['episode'] for k in reviewed_knob}==KNOB_VISUAL
        labels=[]
        verified_windows=defaultdict(set)
        extra_tail=[]
        cases=[]
        for r in reviewed_knob:
            row=by_row[r['row']];g=get_geometry(row);s,e=r['s'],r['e']
            d=record_of(row,s,e,g,mode='MOVE_CLOSED',expression='SUBTASK',intent=SUBTEXT,
                src='visual_fixture_rotate',oid=r['source_operation'],object_id=KNOB,
                confirmation_origin='RGB_four_landmark_review_dark_to_lit_with_visible_knob_and_wrist_rotation',
                boundary_source='retained Final v1.1 grasp and upcoming OPEN boundaries, auxiliary timing',
                source_operation=r['source_operation'])
            assert (g[1][s:e,6]>0).all()
            add_op(db,d);cases.append(d)
            e2=r['release_observation']
            nd=record_of(row,e,e2,g,mode='RELEASE',expression='PATH',intent=None,
                src='fixture_detach_candidate',oid=r['source_operation'],object_id=KNOB,
                confirmation_origin='audited_release_event_plus_observed_open_command',
                nonplacement_release=True,source_operation=r['source_operation'])
            assert (g[1][e:e2,6]<0).all()
            add_op(db,nd)
            for vl in (4,8,12):
                if e2-e>=vl and g[4][e2-vl:e2+1].all() and g[5][e2-vl]:
                    extra_tail.append(dict(op=nd['id'],row=row['row'],t=e2-vl,valid_length=vl,mode='RELEASE',
                                  origin='fixture_detach_candidate',pool='isolated_nonplacement_runtime_unverified'))
        for x in retry_candidates:
            row=by_row[x['row']];s,e=x['start'],x['end'];g=get_geometry(row)
            name=x['final_grasp_aux']['object']
            d=record_of(row,s,e,g,mode='GRASP',expression='BOTH',intent=f'Grasp the {object_phrase(name,row["task"])}.',
              src='same_target_retry_overlay',oid=str(x['first_close']),object_id=name,
              source_has_physically_verified_final_grasp=True,previous_attempt_status=x['first_failure_aux']['event'],
              confirmation_origin='same named target in optional archived failure and subsequent stable grasp',
              requires_intent_path_human_signoff=True,seam=x['seam'],seam_gap_m=x['seam_gap_m'],seam_gap_px=x['seam_gap_px'],
              execution_path=x['execution_path'],intent_path=x['intent_path'])
            if row['source']=='cf':d.update(expression='PATH',subtask=None)
            add_op(db,d);cases.append(d)
        for rid,ds in hist.items():
            row=by_row[rid];q,a,xyz,uv,good,kp=get_geometry(row)
            for d in ds:
                bx=d['boundary_event'] or {}
                if not d['mode'] or bx.get('event') not in ('GRASP_COMPLETE','RELEASE_COMPLETE'):continue
                s,e=d['start'],d['end']
                for L in LENS:
                    u=e-L
                    if u>=s and good[u:e+1].all() and kp[u]:
                        db.execute('INSERT INTO local_start_span VALUES(?,?,?,?,?,?,?,?)',
                             (rid,row['source'],d['mode'],L,u,u+1,'historical_event_aligned',d['id']))
        new_visual=[]
        for rid in sorted(by_row):
            r=by_row[rid]
            if r['source']=='expert' and r['task']==0:
                new_visual.extend(scan_rgb_knob(r))
        (out/'knob_rgb_indicator_proposals.jsonl').write_text(''.join(json.dumps(z)+'\n' for z in new_visual))
        # Route versions are compact range references; they never multiply physical keys.
        db.execute("""INSERT INTO condition_route SELECT id,'PATH',origin FROM operation WHERE expression IN ('PATH','BOTH')""")
        db.execute("""INSERT INTO condition_route SELECT id,'SUBTASK',origin FROM operation WHERE expression IN ('SUBTASK','BOTH')""")
        delta_by=defaultdict(list)
        for d in cases:delta_by[d['row']].append(d)
        for rid,ds in delta_by.items():
            g=get_geometry(by_row[rid])
            for d in ds:
                u,v=d['start'],d['end']
                ok=g[4];kp=g[5]
                for t in range(u,v-15):
                    if kp[t] and ok[t:t+17].all():
                        db.execute('INSERT INTO complete_window_span VALUES(?,?,?,?,?)',(d['id'],rid,t,t+1,d['origin']))
        assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
    (out/'fixture_and_retry_operation_examples.json').write_text(json.dumps(cases,indent=2,ensure_ascii=False)+'\n')
    with gzip.open(out/'additional_isolated_fixture_tails.jsonl.gz','wt') as f:
        for z in extra_tail:f.write(json.dumps(z)+'\n')


def sample_from_index(out, operation_id, t, length=16, intent_type='PATH', path_variant='execution'):
    """Resolve a candidate to original labels. Auxiliary metadata are not training inputs."""
    from wan_v2_event_contract import condition_path, load_window
    with open_db(out) as db:
        record,row=db.execute('SELECT o.record,e.record FROM operation o JOIN episode e ON e.id=o.rowid WHERE o.id=?',
                              (operation_id,)).fetchone()
        if db.execute('SELECT COUNT(*) FROM condition_route WHERE operation_id=? AND intent_type=?',
                      (operation_id,intent_type)).fetchone()!=(1,):
            raise ValueError('unavailable route')
    d,r=json.loads(record),json.loads(row)
    if length not in (4,8,12,16) or length<16 and t+length!=d['end']:
        raise ValueError('unsupported real supervision length or misaligned isolated tail')
    # load_window retains the exact old labels. The mandatory path in that old loader
    # is for finding sample features only and is discarded for a text-only candidate.
    g=get_geometry(r);s,e=d['start'],d['end']
    if not g[4][s:e+1].all():raise ValueError('cannot build lawful projection in this audit')
    p=d.get(path_variant+'_path') or path_record(g[3][s:e+1])
    terminal='CLOSE' if d['mode'] in ('GRASP','MOVE_CLOSED') else 'OPEN'
    views,fields,action,arm,obj=load_window(r,d|dict(path=p,terminal=terminal),t,length)
    condition=dict(path=fields[0] if intent_type=='PATH' else None,object_mask=fields[1],terminal_grip=fields[2],
                   proprio=fields[3],current_geometry=fields[4],geometry_valid=fields[5],mode=d['mode'],
                   subtask_text=d['subtask'] if intent_type=='SUBTASK' else None,intent_type=intent_type)
    return dict(views=views,condition=condition,action=action,arm=arm,obj=obj,
                physical_key=(r['source'],r['task'],r['episode'],t,length))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);apply(p.parse_args().out)
