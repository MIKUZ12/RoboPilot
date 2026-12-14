"""Report offline controls separately from the Warp rollouts."""
import json,os,csv
from pathlib import Path
from statistics import mean
out=Path(os.environ['OUT'])
tasks=json.loads((out/'tasks.json').read_text())
def read(p):return json.loads(p.read_text())
def write(name,data):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for d in data for k in d)))
        w.writeheader()
        w.writerows(data)
native='-a800' in out.name
def detail(task,log):
    raw=Path(os.environ['D'])/'eval_result/RoboDojo'/task/'OpenWAM/arx_x5'/('0_'+log.parent.name)
    files=list(raw.glob('*/_result.json'))
    if len(files)!=1:raise ValueError('missing or duplicate native result')
    f=files[0]
    records=read(f)['details']
    row=records['0']
    if len(records)!=1 or row.get('error') or row['layout_id'] not in ((0,1,2,3) if task=='fill_egg_holder' else (0,)): raise ValueError('invalid record')
    videos=list(f.parent.glob('episode_0000000_*.mp4'))
    if len(videos)!=3:raise ValueError('missing videos')
    if native:
        import cv2,numpy as np
        lengths=[]
        for path in videos:
            v=cv2.VideoCapture(str(path))
            first=None
            n=0
            changed=False
            while True:
                ok,img=v.read()
                if not ok:break
                if first is None:first=img
                if not changed and cv2.absdiff(first,img).max()>16:changed=True
                n+=1
            v.release()
            if n<2 or not changed:raise ValueError('static or missing RGB '+path.name)
            lengths.append(n)
            if '_head_' in path.name:cv2.imwrite(str(log/'frame0000.png'),first)
        if len(set(lengths))!=1:raise ValueError('camera length mismatch')
        frames=lengths[0]
    else:
        cams=[json.loads(x) for x in (log/'camera.jsonl').read_text().splitlines()]
        if min(len({c['sha'][i] for c in cams}) for i in range(3))<2: raise ValueError('static camera')
        frames=len(cams)
    if any(x in (log/'sim.log').read_text(errors='replace') for x in ('unhandled exception during reset/run_eval','ERROR_DEVICE_LOST','Camera observation capture failed')):raise ValueError('simulator error')
    return dict(task=task,layout=row["layout_id"],success=row['success'],score=100*row['score'],views=frames,
                result=str(f),sim=str(log),nonrigid_unverified=not native and task in ('fold_clothes','pour_liquid_into_cup'))
offline=[read(out/(t+'.offline.json')) for t in tasks if (out/(t+'.offline.json')).exists()]
summary={'step':int(out.name.split('step')[1].split('-')[0]),'renderer':'Isaac Sim 5.1 native' if native else 'Warp RGB','seed':0,'requested_layout':0,'denoise_steps':10,'closed_loop_plan':'none'}
if out.name.endswith('-terra'):
    summary['closed_loop_plan']='Steer-S1 gpt-6.1-terra TCP with SAM2 reference'
if offline:
    write('offline.csv',offline)
    summary['training_windows']={'n':len(offline),'wins':sum(r['guided']<r['empty'] for r in offline),
                                 **{k:mean(d[k] for d in offline) for k in ('guided','empty','delta')}}
data=[]
for task in tasks:
    if task=='dlc': continue
    logs=[x for x in out.glob('rp35*/'+task) if x.is_dir()]
    if not logs: continue
    log=max(logs,key=lambda p:p.stat().st_mtime_ns)
    try:
        if (log/'exit').exists() and int((log/'exit').read_text()):raise ValueError('exit '+(log/'exit').read_text().strip())
        row=detail(task,log)
        if out.name.endswith('-terra'):
            records=[read(p) for p in sorted((log/'terra').glob('input_*.json'))]
            if not records:raise ValueError('missing planner outputs')
            decisions=[read(p) for p in (log/'terra').glob('episode_*/decision_*.json')]
            if len(decisions)<len(records):raise ValueError('missing decision logs')
            row.update(decisions=len(records),guided=sum(any(r['plans'].values()) for r in records),
                       with_reference=sum(any(any(x) for x in r['masks']) for r in records),
                       complete=sum(r['mode']=='complete' for r in records),
                       reuses=sum(any(pid and pid==a['plans'][k] for k,pid in b['plans'].items()) for a,b in zip(records,records[1:])),
                       model=','.join(sorted({str(d['model']) for d in decisions})))
            if any(r.get('object_enabled') for r in records):
                summary['closed_loop_plan']='Terra ordered EEF / OBJECT with SAM2, TCP fallback'
                row['object_chunks']=sum(any(s['entity']=='OBJECT' for arm in r['segments'] if arm for s in arm['segments']) for r in records)
        data.append(row)
    except Exception as e:data.append(dict(task=task,error=str(e),sim=str(log)))
if data:
    write('closed.csv',data)
    good=[r for r in data if 'score' in r]
    summary['errors']=[r['task'] for r in data if 'error' in r]
    for name,subset in [('closed_loop',good),('without_cloth_liquid',[r for r in good if not r['nonrigid_unverified']])]:
        if subset:
            summary[name]=dict(n=len(subset),successes=[r['task'] for r in subset if r['success']],
                               mean_score=mean(r['score'] for r in subset),sr=mean(int(r['success']) for r in subset))
if data and out.name.endswith('-terra') and (out.with_name(out.name.removesuffix('-terra'))/'closed.csv').exists():
    with (out.with_name(out.name.removesuffix('-terra'))/'closed.csv').open() as f:
        baseline={r['task']:r for r in csv.DictReader(f)}
    pairs=[]
    for row in good:
        if row['task'] not in baseline or not baseline[row['task']].get('score'):continue
        base=baseline[row['task']]
        if int(base['layout'])!=row['layout']:raise ValueError('layout mismatch')
        pairs.append(dict(task=row['task'],layout=row['layout'],baseline=float(base['score']),terra=row['score'],
                          delta=row['score']-float(base['score']),success=row['success'],decisions=row['decisions'],
                          guided=row['guided'],reference=row['with_reference'],reuse=row['reuses'],complete=row['complete']))
    if pairs:
        write('comparison.csv',pairs)
        summary['matched']=dict(n=len(pairs),better=sum(r['delta']>0 for r in pairs),worse=sum(r['delta']<0 for r in pairs),
            equal=sum(r['delta']==0 for r in pairs),mean_delta=mean(r['delta'] for r in pairs),
            **{k:sum(r[k] for r in pairs) for k in ('decisions','guided','reference','reuse','complete')})
print(json.dumps(summary,indent=2))
(out/'report.json').write_text(json.dumps(summary,indent=2))
