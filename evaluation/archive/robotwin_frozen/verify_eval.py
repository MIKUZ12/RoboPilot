"""Independent post-run audit of RoboTwin admission, frozen versions, decisions and native executions."""
import argparse,hashlib,sqlite3,csv,sys,collections,concurrent.futures,time,statistics,math
from pathlib import Path
from functools import lru_cache
from rt37_jitter_eval.common import *
from rt37_jitter_eval.evidence import jaw
from rt37_jitter_eval import steering as st
from rt37_jitter_eval.lessons import digest,canonical
import numpy as np
M=read(X/'protocol/protocol.json')
A=X/'audit'
DB=Path(os.environ['ZD'])/'pool.sqlite'
assert len(set(M['tasks']))==50 and set(tasks)==set(M['tasks'])
assert M['checkpoint']=='19d25288a1b5415f5f626d291677be519b7c9cddefc870dffa5840f58f57eef4'
assert M['seeds']==dict(practice=3000000,c2c=100000,c2r=100000)
CAP=M['practice_by_task']
assert set(CAP)==set(tasks) and all(1<=n<=3 for n in CAP.values()) and sum(CAP.values())==103
assert M['per_task']['c2c']==M['per_task']['c2r']==5
def count_for(m,t):return CAP[t] if m=='practice' else 5
def budget():
    plan=read(X/'protocol/budget.json')
    assert plan['practice_by_task']==CAP and plan['per_environment']==5 and plan['practice']==103 and plan['formal']==500
    clean=bool(plan.get('clean_restart',False))
    assert plan['retained_before_switch']==(0 if clean else 2)
    with sqlite3.connect(f'file:{DB}?mode=ro',uri=True) as db:
        outside=dict(db.execute("select id,lane from cases where status='excluded'"))
    assert len(outside)==len(plan['excluded'])==(0 if clean else 27) and outside=={a['id']:a['lane']for a in plan['excluded']}
    cancelled=plan['cancelled_lanes']
    assert len(cancelled)==(0 if clean else 16) and cancelled=={a['lane']:a['id']for a in plan['excluded'] if a['status']=='running'}
    for lane,case in cancelled.items():
        d=X/'stations'/lane
        assert read(d/'resolved.json')['case']==case and read(d/'budget_closed.json')['kind'] in ('next','plan','done','reject')
    assert not any((X/'receipts'/a/'result.json').exists() for a in outside)
    return dict(retained=plan['retained_before_switch'],excluded=len(outside),cancelled=len(cancelled),plan_sha256=sha(X/'protocol/budget.json'))

def keys(mode,task):
    with sqlite3.connect(f'file:{DB}?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        rows=list(map(dict,db.execute('select * from cases where task=? and mode=? and status!=\'excluded\' order by seed',(task,mode))))
    return rows
def admit(mode,task):
    listing=keys(mode,task)
    valid=[];rejects=[];summary=[]
    start=M['seeds'][mode]
    for j,r in enumerate(listing):
        seed=start+j;k=r['id']
        assert seed==r['seed'] and k==f'{mode}/{task}/seed-{seed}',r
        exp=X/'leases'/k/'expert.json';e=read(exp)
        assert e['case']==k and e['seed']==seed and e['task']==task and e['config']==M['configs'][mode] and e['mode']==mode
        assert e['eligible']==(r['status']=='done') and r['status'] in ('rejected','done') and r['finished']>=r['started']
        why=''
        if e['eligible']:
            assert e['plan_success'] and e['limit']==M['limit'][task] and e['instruction'].strip() and e['reset_max_abs']<=1.e-3
            if mode=='c2r':
                index=int(e['lane'].split('-')[1])
                if index>=31:
                    assert e['clutter_match'] and len(e['texture_ids'])==2
                    q=e['clutter_bounds'];dx=.3 if task in ('put_bottles_dustbin','dump_bin_bigbin') else 0.
                    assert q['bias']==[dx,0] and np.allclose(q['x'],[-.59+dx,.59+dx]) and np.allclose(q['y'],[-.34,.34])
                    assert all(v is None or v.startswith('unseen/')for v in e['texture_ids'])
                else:assert task not in ('put_bottles_dustbin','dump_bin_bigbin')
            assert e['version']==(len(valid) if mode=='practice' else CAP[task])
            assert e['skill']==r['skill'] and e['version']==r['version']
            valid.append(k)
        else:
            assert not (X/'receipts'/k/'result.json').exists() and not (X/'episodes'/k/'episode.json').exists()
            why=e.get('exception') or ('unstable' if 'unstable'in e else 'expert_failed')
            rejects.append(k)
        summary.append(dict(case=k,stage=mode,task=task,seed=seed,eligible=int(e['eligible']),index=len(valid)if e['eligible'] else '',
            reason=why,version=e['version'],expert_s=round(e['seconds'],3),expert_sha256=sha(exp),lane=r['lane']))
    assert len(valid)==count_for(mode,task) and valid[-1]==listing[-1]['id'],(mode,task,len(valid))
    assert len(listing)==len(valid)+len(rejects)
    return valid,summary
@lru_cache(maxsize=256)
def version(t,i):
    p=X/'skills'/t
    if i==0:
        first=read(p/'v1/input.json')['previous']
        assert first['task']==t and first['version']==0 and first['last'] is None and not first.get('lessons')
        return first
    d=p/f'v{i}';a=read(d/'skill.json')
    b=read(d/'input.json')
    card=a['card'];prior=version(t,i-1)
    assert card['version']==i and card['task']==t and len(card['lessons'])==2*i
    assert b['previous']==prior and a['prior']==digest(prior) and a['digest']==digest(card)
    assert b['version']==i and b['episode']['task']==t and b['task_recipe']==read(X/'protocol/rules.json')[t]
    assert b['score']==card['last']['score'] and a['review']['input_digest']==digest(b)
    assert a['review']['model']==M['policy'] and a['review']['effort']=='medium'
    assert a['case'].startswith('practice/'+t+'/seed-') and a['checkpoint']==M['checkpoint']
    assert sha(d/'observations.jpg')==a['hashes']['image_sha256'] and sha(d/'SKILL.md')==a['markdown_sha256']
    assert json.loads((d/'SKILL.md').read_text().split('~~~json\n',1)[1].split('\n~~~',1)[0])==card
    if i==CAP[t]:
        f=read(p/'freeze.json')
        assert f['task']==t and f['version']==i and f['digest']==digest(card) and f['file_sha256']==sha(d/'skill.json')
        assert [read(p/f'v{j}/skill.json')['case']for j in range(1,i+1)]==f['cases']
        assert not (p/f'v{i+1}').exists()
    return card
USAGE=('prompt_tokens','cached_input_tokens','completion_tokens','reasoning_tokens','total_tokens')
def counted(meta):
    obs=meta.get('usage') or {}
    valid=all(isinstance(obs.get(k),int) for k in ('prompt_tokens','completion_tokens','total_tokens'))
    return dict(usage_received=int(valid),**{k:int(obs.get(k,0)or 0)for k in USAGE})
def one(key):
    mode,t,v=key.split('/')
    f=X/'episodes'/key
    ep=read(f/'episode.json')
    r=read(f/'receipt.json')
    receipt=read(X/'receipts'/key/'result.json')
    exp=read(X/'leases'/key/'expert.json')
    assert ep['case']==key==receipt['case']==r['case']==exp['case']
    assert ep['stage']==mode==receipt['mode']==r['mode'] and ep['task']==t==r['task']==receipt['task']
    assert ep['seed']==int(v[5:])==receipt['seed']==r['seed']==exp['seed']
    assert ep['config']==exp['config']==M['configs'][mode]
    assert ep['checkpoint']==r['checkpoint']==M['checkpoint']
    assert ep['instruction_type']=='unseen' and ep['instruction']==exp['instruction'] and r['instruction_sha']==hashlib.sha256(ep['instruction'].encode()).hexdigest()
    assert ep['step_limit']==exp['limit']==M['limit'][t]
    assert ep['scene_max_diff']==exp['reset_max_abs']<=1e-3
    assert exp['eligible'] and exp['plan_success']
    assert receipt['record_sha']==sha(f/'episode.json') and receipt['movie_sha']==ep['movie_sha256']==sha(f/'replay.mp4')
    i=ep['version'];card=version(t,i)
    assert i==r['version']==exp['version']==receipt['version']
    assert ep['skill']==r['skill']==exp['skill']==receipt['incoming']==digest(card)
    before=r['previous_score']
    assert before==(card['last']['score'] if i else None)
    if mode=='practice':
        a=read(X/'skills'/t/f'v{i+1}/skill.json')
        assert a['case']==key and a['hashes']['record_sha256']==receipt['record_sha'] and a['hashes']['trace_sha256']==sha(f/'trace.npz')
        assert a['card']['last']['score']==receipt['score'] and receipt['outgoing']==digest(version(t,i+1))
    else:assert i==CAP[t] and receipt['outgoing'] is None
    n=ep['steps']
    assert n==receipt['steps'] and n>0 and n<=ep['step_limit'] and ep['frames']==n+10
    assert ep['success']==(ep['termination']=='SUCCESS')==(receipt['score']==1)
    assert ep['termination']==receipt['termination'] and ep['termination'] in ('TIMEOUT','PLANNER_ERROR','SUCCESS')
    if ep['termination']=='TIMEOUT':assert n==ep['step_limit']
    if ep['termination']=='PLANNER_ERROR':assert n%32==0
    assert len(ep['chunks'])==ep['n_chunks']==receipt['chunks']==math.ceil(n/32)
    with np.load(f/'trace.npz',allow_pickle=False) as z:
        poses=z['state'];tcp=z['world_tcp'];proj=z['head_xy'];cmd=z['command'];issued=z['issued']
    assert cmd.shape==(n,16) and poses.shape==(n+1,16) and tcp.shape==(n+1,2,3) and np.all(np.isfinite(poses))
    assert np.allclose(jaw(poses),tcp,atol=1.e-5) and np.isfinite(cmd).all()
    assert np.array_equal(issued,np.arange(n)//32)
    dist=(np.linalg.norm(np.diff(tcp,axis=0),axis=2)*1000).sum(axis=0)
    calls=errors=0;planner=infer=peak=wall=0;log=[];state=st.start()
    for j,ch in enumerate(ep['chunks']):
        p=f/'plans'/f'{j:03d}'
        z=read(p.with_suffix('.json'));req=z['request'];ans=z['answer'];meta=ans['meta']
        assert req['case']==ans['case']==key and req['chunk']==ans['chunk']==j==ch['chunk']
        a=j*32;b=min(a+32,n)
        assert a==ch['start'] and b==ch['end']
        assert meta==ch['planner'] and ch['guide']==ans['guide']
        assert meta['skills_digest']==r['skill'] and meta['version']==i and meta['previous_score']==before
        assert meta['model']==M['policy'] and meta['effort']==M['reasoning'] and meta['sha256']==req['sha256']==sha(p.with_suffix('.jpg'))
        assert meta['public_feedback']['ledger']==state
        control=req['receipt']
        assert control['executed_steps']==a and control['step_limit']==ep['step_limit']
        assert (control['last_executed'] is None)==(j==0)
        assert set(control)<=set('last_executed grippers active executed_steps step_limit previous_subtask last_chunk_jaw_displacement_cm'.split())
        assert ch['seed']==int.from_bytes(hashlib.sha256(f"rt37-350-{t}/{v}-{j}".encode()).digest()[:4],'big')%(2**31)
        mark=meta['review'];check=mark['check']
        assert mark['use'] in (['initial'] if not i else ['apply','adapt','defer'])
        assert check['lesson'] in ['none']+[item['id']for item in card.get('lessons',[])]
        state=st.reduce(state,check,mark['cue'],j)
        with np.load(p.with_suffix('.npz'),allow_pickle=False)as d:
            assert d['command'].shape==(32,16) and np.array_equal(d['command'][:b-a],cmd[a:b])
            assert np.array_equal(d['state'],poses[a]) and np.isfinite(d['action']).all()
            assert d['images'].shape==(3,240,320,3)
        calls+=int(meta['model_calls']);errors+=meta['attempt']-1;planner+=meta['elapsed'];wall+=ch['planner_wall_s'];infer+=ch['wam_s'];peak=max(peak,ch['peak_GiB'])
        lr=np.linalg.norm(tcp[b]-tcp[a],axis=-1)*1000
        log.append(dict(case=key,chunk=j,first_step=a+1,last_step=b,subtask=ans['guide']['subtask'],version=i,lesson=check['lesson'],use=mark['use'],
                        cue=mark['cue'],guard=check['guard'],fault=check['fault'],effect=check['effect'],mode=check['mode'],tactic=check['tactic'],expect=check['expect'],
                        left=ch['guide']['left']['update'],right=ch['guide']['right']['update'],left_net_mm=round(lr[0],1),right_net_mm=round(lr[1],1),
                        seed=ch['seed'],elapsed_s=round(meta['elapsed'],3),wam_s=round(ch['wam_s'],3),request_attempts=meta['attempt'],
                        guide_sha256=digest(ch['guide']),prompt_sha256=meta['instruction_sha256'],thread_digest=digest(meta['thread']),**counted(meta)))
    row=dict(case=key,stage=mode,task=t,seed=ep['seed'],skill_version=i,prior_score=before,success=int(ep['success']),reason=ep['termination'],steps=n,step_limit=ep['step_limit'],chunks=len(log),
             seconds=round(ep['seconds'],3),sim_s=round(ep['simulation_seconds'],3),terra_s=round(planner,3),planner_wall_s=round(wall,3),wam_s=round(infer,3),peak_wam_gib=round(peak,2),
             left_travel_mm=round(dist[0],1),right_travel_mm=round(dist[1],1),calls=calls,retries=errors,repairs=sum(q['mode']=='repair' for q in log),
             skill_refs=sum(q['lesson']!='none' for q in log),instruction=ep['instruction'],skill_sha256=r['skill'],record_sha256=receipt['record_sha'],movie_sha256=receipt['movie_sha'],
             wrist_flags=len(ep['wrist_events']),lane=ep['lane'],**{k:sum(q[k] for q in log) for k in ('usage_received',*USAGE)})
    return row,log
def csvwrite(f,rows):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.writing')
    with tmp.open('w',encoding='utf-8-sig',newline='')as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(f)
def task(t,workers=8):
    f=A/t;f.mkdir(parents=True,exist_ok=True)
    if (f/'validated.json').exists():
        mark=read(f/'validated.json')
        for n,h in mark['files'].items():assert sha(f/n)==h
        return
    sel=[];candidates=[]
    for mode in ('practice','c2c','c2r'):
        admitted,table=admit(mode,t);sel+=admitted;candidates+=table
    assert len(sel)==10+CAP[t] and sel[:CAP[t]]==read(X/'skills'/t/'freeze.json')['cases']
    with concurrent.futures.ThreadPoolExecutor(workers)as pool:r=list(pool.map(one,sel))
    episodes=[v[0]for v in r];decisions=[d for _,ls in r for d in ls]
    assert len({e['skill_sha256']for e in episodes[CAP[t]:]})==1
    outputs=dict(episodes=episodes,decisions=decisions,candidates=candidates)
    for k,ls in outputs.items():csvwrite(f/(k+'.csv'),ls)
    write(f/'validated.json',dict(task=t,n=len(sel),files={k+'.csv':sha(f/(k+'.csv'))for k in outputs}))
    print('certified',t,flush=True)
if __name__=='__main__':
    print('budget',budget())
    if '--sample' in sys.argv:
        t='click_bell';valid,_=admit('practice',t)
        print('recorded practice evidence',len([one(k)for k in valid]),'versions through',version(t,3)['version'])
    else:
        for t in sys.argv[1:] or tasks:task(t)
