"""Independent per-attempt replay of evidence, statistical unit is a layout within task."""
from pathlib import Path
import csv,json,os,math,collections,io,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from memory37 import sha,digest,write,read,load,points,rubric,cardpath,bank_for_attempt
from stage import DL,E,DE,DH,DP
from review37 import measure,xyz,project
from monitor37 import dojo_motion
from rules37 import review_form,validate
from views import getview
import cv2
cv2.setNumThreads(1)
def lines(p):return [json.loads(t) for t in p.read_text().splitlines() if t.strip()]
def item(root,slot,k):
    receipt=read(root/'decisions'/slot/f'{k}.json')
    return root/'trials'/receipt['tag']/receipt['task']
def localized(path,folder):
    alt=folder/'native'/Path(path).name
    return alt if alt.is_file() else Path(path)
def status(folder,o):
    if (folder/'terminal_planner.json').exists():return 'PLANNER_ERROR'
    return 'SUCCESS' if o['success'] else ('TIMEOUT' if o['steps']==o['limit'] else 'NATIVE_FAILURE')
def one(root,slot,a,deep=True):
    spec=read(root/'design.json');planned=spec['cases'][slot]['layout'];case=read(root/'selection.json')['cases'][slot]
    task=case['task'];l=case['layout'];arm=case['column'];phase=('p1','p2','wam','hybrid')[a-1]
    path=root/'decisions'/slot/f'{a}.json'
    ack=read(path);p=item(root,slot,a)
    result=read(p/'scored.json');rec=read(p/'read.json');scene=read(p/'scene.json')
    first=read(p/'first.json')
    assert (p/'exit').read_text().strip()=='0' or (p/'terminal_planner.json').is_file()
    assert first['action_shape']==[32,80] and first['seed']==42 and first['observations']==1
    assert scene['task']==task and scene['tag']==ack['tag'] and scene['cameras']['head_camera']['std']>3
    assert '# Task notes' not in scene['recipe']
    assert rubric(scene['recipe'])['criteria']['100']
    assets=read(p/'assets.json')
    assert assets['verified'] and assets['unchanged_elsewhere'] and len(assets['locators'])==3 and assets['textures']==6
    assert assets['catalog']==sha(root/'materials/exact.json')
    assert assets['original']=='6c4b9ec4cd325f6e47d862b87e7dddbe9adc5e9a5aa0f04224c47d0f16a600a8'
    prior,=bank_for_attempt(root,slot,a)
    assert rec['bank']==[prior] and rec['previous_score']==(prior['last'] or {}).get('score')
    assert rec['version']==min(2,a-1) and rec['test']==(a>2) and rec['hybrid']==result['hybrid']==(a in (2,4))
    assert rec['digest']==digest([prior])==result['context']
    assert len(prior['results'])==len(prior['playbook'])==min(a-1,2)
    assert len(prior['lessons'])==3*len(prior['results'])
    assert not (root/'skills'/slot/'v3').exists()
    if a>1:assert rec['read_at']>=read(root/'decisions'/slot/f"{min(2,a-1)}.json")['finished']-18
    assert ack['previous_digest']==digest(prior) and ack['updated']==(a<3)
    assert sha(p/'scored.json')==ack['score_sha'] and sha(p/'public.npz')==result['observation_sha']
    assert sha(p/'blocks.json')==result['blocks_sha']
    assert result['steps']<=result['limit'] and result['chunks']==(result['steps']+31)//32
    assert result['frames'] in (result['steps']-1,result['steps'],result['steps']+1)
    assert result['column']==rec['column']==arm
    for obj in [rec,result,ack]:
        assert obj['slot']==slot and obj['task']==task and obj['attempt']==a and obj['layout']==l
    assert scene['tag']==result['tag']==p.parent.name
    f=localized(result['raw'],p)
    assert sha(f)==result['raw_sha']
    from_stop=(p/'terminal_planner.json').is_file()
    if from_stop:
        row=read(f)
        assert row==read(p/'terminal_planner.json')
        assert row['stop']=='give_up' and not row['native_result_file'] and not row['success']
        assert row['source']==result['score_source']=='recovered_from_recorded_native_transition_counters'
        assert ack['stopped'] and a in (3,4) and not ack['updated']
        assert row['error']==sha(p/'planner_exit.txt') and (p/'planner_exit.txt').read_text().strip().endswith('RuntimeError: Repeated give-up')
        assert row['evidence']==sha(p/'score_trace.json') and row['last']==read(p/'score_trace.json')['events'][-1]
        assert all(z['mode']=='give_up'for z in row['unexecuted_decisions']) and len(row['unexecuted_decisions'])==3
        assert row['task']==task=='pack_objects_into_box' and row['native']['gradient']==[10,25,50,100]
        assert row['last']['remaining']>0 and row['last']['mode']=='transition' and not row['last']['violations']
        n=row['last']['credited'];assert n==row['last']['reached'] and 0<=n<=4
        assert row['score']==[0,10,25,50,50][n]/100 and row['step_count']==result['steps']
        assert sha(p/'observations_including_stop.npz')==row['unaligned_sha']
        with np.load(p/'observations_including_stop.npz',allow_pickle=False)as original,np.load(p/'public.npz',allow_pickle=False)as aligned:
            for k in aligned.files:
                if k in ('tcp','obs'):
                    assert original[k].shape==(row['step_count']+1,20)
                    assert np.array_equal(aligned[k],original[k][:-1])
                else:assert np.array_equal(aligned[k],original[k])
        notes=sorted((p/'terra/episode_0000').glob('decision_*.json'))
        assert all(read(z)['mode']=='give_up' for z in notes[-3:])
    else:
        row=read(f)['details']['0']
        assert not row.get('error')
    assert row['layout_id']==l and row['score']==result['score']
    assert row['success']==result['success']==ack['success'] and points(result)==ack['score']
    assert [v['camera'] for v in result['videos']]==['head','left_wrist','right_wrist']
    for v in result['videos']:
        assert v['n']==result['frames']
        if deep:assert sha(localized(v['path'],p))==v['sha']
    evidence=read(p/'evidence.json');measured=measure(p,result)
    if a>2:assert ack['next_digest']==ack['previous_digest']
    else:
        newer=load(slot,a,root);dest=cardpath(root,slot,a)
        data=read(dest/'skill.json');req=read(dest/'review_input.json');ad=data['advice']
        assert req['official']['score']==ack['score'] and req['official']['success']==ack['success']
        assert req['conditions']==rubric(scene['recipe']) and req['prior_skill']==prior
        assert req['log']==evidence
        if arm=='solo':assert req['training_example'] is None
        else:assert req['training_example']['uid']==read(dest.parent/'sources.json')['uids'][0]
        assert data['review']['input_digest']==digest(req) and data['review']['model']==spec['agent']
        assert data['review']['image_sha256']==sha(dest/'observations.jpg') and data['review']['train_sha256']==(sha(root/'training_views'/(req['training_example']['uid']+'.jpg')) if arm=='read' else None)
        assert data['origin']==ack['tag'] and data['prior']==ack['previous_digest'] and data['score_sha']==ack['score_sha']
        assert newer['results'][:-1]==prior['results'] and newer['lessons'][:-3]==prior['lessons']
        validate(ad,review_form(result['chunks'],prior))
        assert newer['last']['score']==ack['score'] and newer['last']['success']==ack['success']
        assert digest(newer)==ack['next_digest']
        assert all(q['block']<result['chunks'] for q in newer['lessons'][-3:])
        assert newer['lessons'][-3:]==[dict(id=prefix+str(a),kind=kind,**ad[kind])for prefix,kind in [('W','wam'),('R','recovery'),('S','switch')]]
    ctx=lines(p/'context.jsonl')
    assert ctx and all(q['version']==rec['version'] and q['score']==rec['previous_score'] and q['bank_digest']==rec['digest'] and
        q['knowledge']==digest(prior) and q['time']>rec['read_at']-2 and q['count']==rec['version'] for q in ctx)
    access=lines(p/'access.jsonl')
    if arm=='read':
        bank=read(root/'skills'/slot/'sources.json')
        assert len(set(bank['uids']))==3 and bank['task']==task and access[0]['index']==1
        refs={}
        for index,uid in enumerate(bank['uids'],1):
            meta,jpg=getview(root/'training_views',uid)
            assert meta['source']=='original' and meta['draws']>0 and meta['task']==('classify_objects' if task=='classify_objects_by_language' else task)
            refs[index]=(uid,digest(meta),sha(root/'training_views'/(uid+'.jpg')))
        for q in access:
            if q['index']:assert refs[q['index']]==(q['uid'],q['metadata'],q['image'])
            else:assert not q['uid']
    else:
        assert not (root/'skills'/slot/'sources.json').exists() and access and not any(t['index'] or t['uid'] for t in access)
    calls=sorted({q['uid'] for q in access if q['uid']})
    assert calls==result['sources']
    with np.load(p/'public.npz',allow_pickle=False)as z:
        ctrl,obs,tcp,cmd=[z[k] for k in ('control','obs','tcp','cmd_tcp')]
        assert obs.shape==tcp.shape==(result['steps'],20)
        assert ctrl.shape==cmd.shape==(result['chunks'],32,20)
        assert all(np.isfinite(v).all() for v in [ctrl,obs,tcp,cmd])
        x=xyz(tcp.reshape(-1,2,10));y=xyz(cmd.reshape(-1,2,10))
        distance=np.linalg.norm(np.diff(x,axis=0),axis=2).sum(0)*1000
        error=np.linalg.norm(x[1:]-y[:len(x)-1],axis=2)*1000
    stream=read(p/'blocks.json')
    assert len(stream)==len(evidence['blocks'])==result['chunks']==len(measured['blocks'])
    rows=[];active=None;can=False;total_direct=0;used=0
    for i,b in enumerate(stream):
        q=evidence['blocks'][i]
        assert all(q[k]==v for k,v in measured['blocks'][i].items())
        d=b['decision'];u=b['execution'];choice=b['route']
        assert choice in ('WAM','KEYPOSE') and b['frame']==q['block']==i
        assert any(q['decision']==d for q in ctx) and any(r['decision']==d and r['index']==u['demo'] for r in access)
        plan=read(p/'terra'/('input_%04d.json'%d))
        note,=list((p/'terra/episode_0000').glob(f'decision_{d:04d}_*.json'))
        g=read(note)
        assert g['model']==spec['agent'] and g['coordinate_frame']=='vlm_tshape'
        assert g['route']==choice==q['route']==u['route']==plan['route'] and u['check']==g['check']==q['interpretation']
        assert g['program']==u['program']==q['program'] and g['route_reason']==q['route_reason']==u['reason']
        assert u['permission']==(a in (2,4) and can) and u['previous']==active
        assert g['subtask']==q['subtask']==b['subtask'] and g['target_bboxes']==b['boxes']
        assert g['review_use']==b['review_use'] and g['review_cue']==b['review_cue']
        if i:
            prev=read(p/'terra'/('input_%04d.json'%stream[i-1]['decision']))
            assert u['public_feedback']==dojo_motion(tcp[(i-1)*32:i*32+1],cmd[i-1],prev)
        else:assert u['public_feedback'] is None
        direct=choice=='KEYPOSE';take=direct and active!='KEYPOSE';handback=(not direct and active=='KEYPOSE')
        if direct:
            assert u['permission'] and 1<=len(u['program'])<=4 and b['seed'] is None
            assert all(v['entity']=='KEYPOSE' for s in plan['segments'] if s for v in s['segments'])
            assert all(len(v['path'])==33 for s in plan['segments'] if s for v in s['segments'])
            assert u['schedule']['truncated']==(u['schedule']['planned_ticks']>32)
            total_direct+=1;used+=q['span'][1]-q['span'][0]
        else:
            assert b['seed']==42+i and not g['program'] and all(v['entity'] in ('OBJECT','EEF') for s in plan['segments'] if s for v in s['segments'])
            if handback:assert all(not pid or int(pid.split('_')[-1])==d for pid in plan['plans'].values())
            if b['mode']=='guide':can=True
        active=choice
        ch=u['check']
        z=dict(task=task,layout=l,column=arm,phase=phase,slot=slot,attempt=a,block=i,decision=d,controller=choice,
            first=q['span'][0],end_exclusive=q['span'][1],takeover=take,handback=handback,
            proposal=g['subtask'],route_reason=u['reason'],visible=b['review_cue'],review=b['review_use'],
            lesson=ch['lesson'],mode=ch['mode'],fault=ch['fault'],condition=ch['condition'],effect=ch['effect'],expect=ch['expect'],
            example=u['demo'],seed=b['seed'],program=json.dumps(g['program'],ensure_ascii=False,separators=(',',':')),
            capped=bool(direct and u['schedule']['truncated']),decision_sec=round(float(g['latency_ms'])/1000,2),
            control_sec=round(b['seconds'],3),rejections=len(g.get('validation_errors',[])))
        for side in ('left','right'):
            j=q[side];r=j['mm']
            z.update({side+'_guide':'+'.join(a[0] for a in j['paths']) or 'idle',side+'_age':j['age'],side+'_cmd_mm':r[0],
                side+'_observed_mm':r[1],side+'_error_mm':r[2],side+'_jaw':j['grip'][1]})
        rows.append(z)
    assert result['direct']==total_direct
    tr=read(p/'score_trace.json')['events']if (p/'score_trace.json').is_file()else []
    changes=[r['control'] for r in tr]
    assert changes==sorted(changes) and all(0<=n<=result['steps']for n in changes)
    row=dict(task=task,layout=l,planned_layout=planned,column=arm,phase=phase,slot=slot,attempt=a,version=rec['version'],
        previous=rec['previous_score'],success=ack['success'],score=ack['score'],status=status(p,result),score_source=result.get('score_source','native_result'),steps=result['steps'],budget=result['limit'],
        blocks=len(stream),hybrid=rec['hybrid'],direct=total_direct,direct_steps=used,handoffs=sum(r['takeover'] for r in rows),
        returns=sum(r['handback']for r in rows),truncated=sum(r['capped'] for r in rows),repairs=sum(r['mode']=='repair'for r in rows),
        example_count=len(calls),example_calls=sum(bool(r['uid'])for r in access),
        other_demo=any(r['index']>1 for r in access),proxy=bool(calls and task=='classify_objects_by_language'),
        validation_retries=sum(r['rejections'] for r in rows),planning_sec=round(sum(r['decision_sec']for r in rows),1),
        execution_sec=round(sum(b['seconds'] for b in stream),2),left_mm=round(distance[0],1),right_mm=round(distance[1],1),
        tracking_mm=round(error.mean(),2),tag=ack['tag'],bank=digest(prior),instruction=scene['instruction'],
        image=scene['cameras']['head_camera']['sha256'],asset=case['sha256'])
    return row,rows


def compare(pairs,seed=6219):
    # Differences are always second minus first, paired on layout and task.
    d=np.array([[b['score']-a['score'],100*(int(b['success'])-int(a['success']))]for a,b in pairs])
    n=len(pairs)
    z=collections.Counter((int(a['success']),int(b['success']))for a,b in pairs)
    w=z[0,1];l=z[1,0];b=w+l
    exact=min(1.,sum(math.comb(b,k) for k in range(min(w,l)+1))*2/(2**b))
    by=collections.defaultdict(list)
    for (x,y),row in zip(pairs,d):
        assert (x['task'],x['layout'])==(y['task'],y['layout'])
        by[x['task']].append(row)
    clusters=np.array([np.mean(by[k],axis=0)for k in sorted(by)])
    assert len(set(len(v)for v in by.values()))==1
    rng=np.random.default_rng(seed)
    ci=np.percentile(clusters[rng.integers(len(by),size=(20000,len(by)))].mean(1),[2.5,97.5],axis=0)
    return dict(n=n,wins=w,losses=l,both=z[1,1],neither=z[0,0],difference=round(d[:,0].mean(),3),rate_pp=round(d[:,1].mean(),3),
        score_ci=ci[:,0].round(3).tolist(),rate_ci=ci[:,1].round(3).tolist(),exact=round(exact,6),
        increase=int((d[:,0]>0).sum()),decrease=int((d[:,0]<0).sum()),unchanged=int((d[:,0]==0).sum()))
def aggregate(rows):
    n=len(rows)
    if not n:return dict(n=0,ok=0)
    direct=[x for x in rows if x['direct']]
    subset=lambda rr:dict(n=len(rr),ok=sum(r['success'] for r in rr),score=round(sum(r['score'] for r in rr)/len(rr),3) if rr else None)
    result=subset(rows)
    result.update(rate=round(100*result['ok']/n,2),take=subset(direct),no_take=subset([x for x in rows if not x['direct']]),
        returned=subset([x for x in rows if x['returns']>0]),times=dict(collections.Counter(x['status']for x in rows)))
    for f in ['direct','direct_steps','handoffs','returns','blocks','steps','truncated','repairs','other_demo','validation_retries','example_calls']:
        result[f]=sum(x[f] for x in rows)
    return result
def organize(rows):
    stats={};bank={(z['task'],z.get('planned_layout',z['layout']),z['column'],z['phase']):z for z in rows}
    names=sorted(set(k[0] for k in bank))
    for method in ['solo','read']:
        stats[method]={}
        for ph in ['p1','p2','wam','hybrid']:
            stats[method][ph]=aggregate([z for z in rows if z['column']==method and z['phase']==ph])
    checks={}
    for a,b in [(('solo','wam'),('read','wam')),(('solo','hybrid'),('read','hybrid')),
                (('solo','wam'),('solo','hybrid')),(('read','wam'),('read','hybrid')),
                (('solo','p1'),('solo','wam')),(('read','p1'),('read','wam')),
                (('solo','p2'),('solo','hybrid')),(('read','p2'),('read','hybrid'))]:
        key='-'.join(a+b)
        pairs=[(bank[(t,l,*a)],bank[(t,l,*b)]) for t in names for l in (4,5,6,7)]
        checks[key]=compare(pairs)
        if len(names)>1 and 'classify_objects_by_language' in names:
            checks[key+'-same']=compare([p for p in pairs if p[0]['task']!='classify_objects_by_language'])
    bytask={t:{col:{ph:aggregate([bank[t,l,col,ph] for l in (4,5,6,7)])for ph in ('p1','p2','wam','hybrid')}for col in ('solo','read')}for t in names}
    return dict(aggregate=stats,contrast=checks,tasks=bytask,totals=aggregate(rows))
def skill_use(records):
    # Count episodes at most once per category. Quotes are planner claims; they never enter the grader.
    by={}
    for col in ('solo','read'):
        by[col]={}
        for stage in ('p1','p2','wam','hybrid'):
            group=[(row,steps) for row,steps in records if row['column']==col and row['phase']==stage]
            result=dict(n=len(group),W=0,R=0,S=0,some=0,new=0,examples=0,other=0,repair=0,after=0,alternate=0,
                    citations=0,steps=0,pairs=0,next_confirmed=0,any_switch_citation_at_handoff=0,switch_citation_at_handoff=0,first_switches=0)
            for row,steps in group:
                keys=set(s['lesson']for s in steps)-{'none'}
                assert len(steps)==row['blocks'] and steps
                assert keys<={kind+str(num)for kind in 'WRS'for num in range(1,min(2,row['attempt']-1)+1)}
                result['some']+=int(bool(keys))
                for field in 'WRS':result[field]+=int(any(k.startswith(field)for k in keys))
                result['new']+=int(any(k.endswith('2')for k in keys))
                result['steps']+=len(steps)
                result['citations']+=sum(s['lesson']!='none'for s in steps)
                result['examples']+=int(bool(row['example_count']))
                result['other']+=int(row['other_demo'])
                result['repair']+=int(row['repairs']>0)
                result['alternate']+=int(any(s['mode']=='alternative'for s in steps))
                result['after']+=int(bool(row['repairs']) and bool(row['success']))
                next_seen=[nxt['effect'] for cur,nxt in zip(steps,steps[1:]) if cur['mode']=='repair']
                result['pairs']+=len(next_seen)
                result['next_confirmed']+=next_seen.count('confirmed')
                switches=[s for s in steps if s['takeover']]
                tagged=sum(s['lesson'].startswith('S')for s in switches)
                result['first_switches']+=len(switches)
                result['switch_citation_at_handoff']+=tagged
                result['any_switch_citation_at_handoff']+=int(tagged>0)
            assert result['n']==40 and result['examples']==(40 if col=='read'else 0)
            by[col][stage]=result
    return by

def reset(root,items):
    slot=items[0]['task'];l=items[0]['layout']
    scenes=[];heads=[]
    for z in items:
        p=item(root,z['slot'],z['attempt'])
        scenes.append(read(p/'scene.json'))
        first=next((p/'terra/episode_0000').glob('decision_0000_*.json'))
        # Native public head frame, compressed for planner. Score pixels were never shown.
        rgb=sorted((p/'terra/episode_0000').rglob('*cam_head.jpg'))
        if (p/'native/initial.jpg').is_file():frame=cv2.imread(str(p/'native/initial.jpg'))
        elif rgb:
            frame=cv2.imread(str(rgb[0]))
        else:
            path=read(p/'scored.json')['videos'][0]['path']
            cap=cv2.VideoCapture(str(localized(path,p)));ok,frame=cap.read();cap.release()
            assert ok
        heads.append(frame)
    assert len({r['asset'] for r in items})==1
    assert set(t['task']for t in scenes)=={slot}
    delta=max(float(np.abs(np.array(t['state'])-np.array(scenes[0]['state'])).max()) for t in scenes)
    imdelta=max(float(cv2.absdiff(im,heads[0]).mean()) for im in heads)
    return dict(task=slot,layout=l,n=len(items),languages=len(set(t['instruction'] for t in scenes)),recipes=len(set(t['recipe']for t in scenes)),
        poses=delta,head_mae=round(imdelta,4),unique_head_hashes=len(set(t['image'] for t in items)),
        unique_cameras=len(set(digest(t['cameras']) for t in scenes)))
def csvout(p,rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    write(p,f.getvalue().encode('utf-8-sig'))
def verify(root,out,deep=True,workers=5):
    spec=read(root/'design.json')
    seal=read(root/'released.json')
    assert seal['design_sha']==sha(root/'design.json') and seal['adapter']==sha(root/'adapter.json')
    assert seal['step']==193340
    assert seal['skill']==sha(root/'robodojo-visual-wam/SKILL.md') and seal['bridge']==sha(root/'terra_bridge.py')
    for f,h in list(read(root/'adapter.json').items())+list(read(root/'transport.json').items()):assert sha(root/f)==h
    for f,h in spec['references'].items():assert sha(root/'training_views'/f)==h
    sel=read(root/'selection.json')
    assert sel['base']==sha(root/'design.json')
    for e in sel['official_exclusions']:
        prefix=root/'exceptions'/e['replacement'].split('-')[0]
        assert e['score'] is None and e['native_unstable'] and e['destination']==e['source']+4
        assert read(prefix/'invalid.json')==e and sha(prefix/'excluded_result.json')==e['official_sha'] and read(prefix/'excluded_result.json')['details']=={}
        assert sha(prefix/'design.json')==e['new_design_sha']
    jobs=[(t,i)for t in spec['cases']for i in (1,2,3,4)]
    assert len(jobs)==spec['episodes']==320 and len(set(jobs))==320
    with ThreadPoolExecutor(workers) as service:
        records=list(service.map(lambda pair:one(root,*pair,deep=deep),jobs))
        rows=[z for z,b in records];blocks=[d for z,b in records for d in b]
        assert len({e['tag'] for e in rows})==320
        sets=[[z for z in rows if z['task']==task and z['planned_layout']==l] for task in spec['tasks']for l in spec['layouts']]
        for subset in sets:
            assert len(subset)==8 and sum(z['hybrid']for z in subset)==4
            assert all(len({e['bank'] for e in subset if e['column']==method and e['attempt']>2})==1 for method in ('solo','read'))
        resets=list(service.map(lambda values:reset(root,values),sets))
    summary=organize(rows)
    summary["usage"]=skill_use(records)
    summary["native_terminal"]=sum(r['score_source']=='native_result'for r in rows)
    summary["recovered"]=[{k:r[k]for k in ('slot','column','phase','task','layout','steps','score','success','status')}for r in rows if r['score_source']!='native_result']
    summary['reset']=dict(n=len(resets),language=sum(r['languages']==1 for r in resets),recipe=sum(r['recipes']==1 for r in resets),
        same_head=sum(r['unique_head_hashes']==1 for r in resets),max_state=max(r['poses']for r in resets),max_head_mae=max(r['head_mae']for r in resets))
    out.mkdir(exist_ok=True,parents=True)
    csvout(out/'episodes.csv',rows);csvout(out/'decisions.csv',blocks);csvout(out/'resets.csv',resets)
    write(out/'episodes.json',rows);write(out/'summary.json',summary);write(out/'resets.json',resets)
    print('verified',len(rows),len(blocks),summary['reset'],flush=True)
    return summary
if __name__=='__main__':verify(DE,DE/'audit')
