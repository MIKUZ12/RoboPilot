"""Render the event-level RoboTwin review from verified result tables and optional paired replays."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from handoff_events import read, read_rows, TIMES
from score_handoff import digest

NAME='RoboTwin_Terra_Timing.html'
EXAMPLES=['c2c/place_object_stand/seed-100002','c2r/place_object_stand/seed-100004']


def build(folder, out, cache=None):
    src=Path(folder)
    timing=read(src/'switch_summary.json')
    counts=read(src/'switch_reasons.json')
    rows=read_rows(src/'switch_events.csv')
    episodes={r['case']:r for r in read_rows(src/'switch_timing.csv')}
    for stage in ('c2c','c2r'):
        assert len([r for r in rows if r['stage']==stage])==counts[stage]['n_entries']
        assert sum(e['stage']==stage for e in episodes.values())==counts[stage]['whole']['n']
    records=[]
    for r in sorted(rows,key=lambda r:(r['case'],int(r['entry']))):
        q={k:r[k] for k in ['case','task','entry','first_step','last_step','step_limit','stage','code','reason',
                            'previous_wam_subtask','direct_subtask','outcome','time_bin','returned','stall_arm',
                            'arm_source','directed_arm','final_success_here','first_program_clipped',
                            'elapsed_budget_pct','first_waypoints','direct_steps','direct_chunks']}
        for key in ('previous_left','previous_right'):
            q[key]=[round(float(r[key+'_'+x]),1) for x in ['requested_mm','observed_mm','mean_error_mm']]
        for key in ('first_direct_left','first_direct_right'):
            q[key]=[round(float(r[key+'_'+x]),1) for x in ['requested_mm','observed_mm','final_error_mm']]
        records.append(q)
    cases=[]
    media=[]
    for idx,k in enumerate(EXAMPLES):
        e=episodes[k]
        row=next(r for r in rows if r['case']==k and r['entry']=='1')
        assert row['outcome']==['lost','gained'][idx] and row['first_step']=='33'
        assert row['stall_arm']=='right' and row['arm_source']=='explicit'
        example=dict(key=k,steps=int(e['steps']),old_steps=int(e['old_steps']),success=int(e['success']),
                     left=round(float(row['previous_left_observed_mm']),1),
                     right=round(float(row['previous_right_observed_mm']),1),
                     target=round(float(row['first_direct_right_requested_mm']),1),
                     err=round(float(row['first_direct_right_final_error_mm']),1),reason=row['reason'])
        cases.append(example)
        if cache:
            for side in ('ref','now'):
                parent=Path(cache)/side/k
                meta=read(parent/'verified.json')
                clip=parent/'view.mp4'
                assert meta['case']==k and meta['group']==side and digest(clip)==meta['clip_sha256']
                content=base64.b64encode(clip.read_bytes()).decode()
                media.append('<script class="mp4" id="'+side+str(idx)+'" type="application/octet-stream">'+content+'</script>')
    task_context={}
    if (src/'tasks.csv').is_file():
        metrics=read(src/'summary.json')['per_mode']
        for mode in ('c2c','c2r'):
            tasks=[e for e in read_rows(src/'tasks.csv') if e['stage']==mode]
            assert len(tasks)==50 and all(int(e['n'])==5 for e in tasks)
            def difference(e):
                return (int(e['successes'])-int(e['old_successes']),e['task'])
            def task(e):
                return [e['task'],int(e['old_successes']),int(e['successes'])]
            ordered=sorted(tasks,key=difference)
            q=metrics[mode]
            task_context[mode]=dict(up=q['tasks_up'],down=q['tasks_down'],level=q['tasks_equal'],
                                    ci=q['delta_task_bootstrap_95_pp'],positive=[task(t) for t in ordered[-4:][::-1]],
                                    negative=[task(t) for t in ordered[:4]])
    doc=dict(total=len(episodes),counts=counts,events=records,bins=TIMES,timing=timing,cases=cases,
             tasks=task_context,video=bool(cache))
    text=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c').replace('&',r'\u0026')
    template=Path(__file__).with_name('timing.html.in').read_text()
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(template.replace('%%DATA%%',text).replace('%%MEDIA%%','\n'.join(media)))
    print(out.name,len(records),'switches /',len(media),'clips /',out.stat().st_size,'bytes',digest(out)[:10])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--cache',type=Path)
    v=p.parse_args()
    build(v.folder,v.out or v.folder/NAME,v.cache)
