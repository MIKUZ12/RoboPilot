"""Finite, resumable RoboTwin evaluation coordinator. Skills are derived only from disjoint Clean practice."""
from pool37 import *
from guided import Guided,MODEL,validate,st,previous_score,canonical
from review import review
from rt37_jitter_eval.evidence import pack
import os,time,sys,shutil,traceback,re,atexit,fcntl
from PIL import Image
import io
from rt37_jitter_eval import bus
from contextlib import contextmanager
from collections import deque
import base64
class Fair:
    def __init__(self,cap):
        self.wait=deque();self.cond=threading.Condition();self.active=0;self.cap=cap
    @contextmanager
    def access(self):
        t=object()
        with self.cond:
            self.wait.append(t)
            while self.wait[0] is not t or self.active>=self.cap:
                self.cond.wait(1)
            self.wait.popleft();self.active+=1;self.cond.notify_all()
        try:yield
        finally:
            with self.cond:
                self.active-=1
                try:self.cap=min(90,max(2,int((Z/'live_limit').read_text())))
                except Exception:pass
                self.cond.notify_all()
budget=Fair(int((Z/'live_limit').read_text()))
P=Path(os.environ['ZH'])/'private'
def drop(client):
    if client is None:return
    try:client.close()
    finally:atexit.unregister(client.close)
def identity(a):
    return dict(task=a['task'],seed=a['seed'],mode=a.get('mode',a.get('stage')),skill=a['skill'],version=a['version'])
def strictguide(g):
    validate(g)
    for a in ARMS:
        arm=g[a]
        if arm['update']=='issue' and not (arm['eef'] or arm['carry']):
            raise ValueError('An issued guidance must contain a valid EEF or carry path. Use idle/keep otherwise.')
class Handler:
    def __init__(self,lane,pool):
        self.lane=lane;self.pool=pool
        self.client=self.case=None
        self.history=[]
        self.loc=X/'stations'/lane
    def close(self):
        drop(self.client);self.client=None;self.case=None;self.history=[]
    def begin(self,case,idx,exp):
        self.close()
        self.case=case
        self.session=dict(state=st.start(),rejected=[])
        self.card=read_skill(exp['task'],exp['version'],exp['mode']!='practice')
        assert digest(self.card)==exp['skill']
        self.out=X/'episodes'/case
        record(self.out/'receipt.json',dict(**identity(exp),case=case,checkpoint=weights,previous_score=previous_score(self.card),instruction_sha=hashlib.sha256(exp['instruction'].encode()).hexdigest()))
        for n in range(idx):
            z=read(self.out/'plans'/f'{n:03d}.json')['answer']
            assert z['chunk']==n and z['meta']['skills_digest']==exp['skill']
            rr=z['meta']['review']
            self.session['state']=st.reduce(self.session['state'],rr['check'],rr['cue'],n)
            self.history.append(dict(chunk=n,guide=z['guide']))
    def plan(self,r,exp):
        case=r['case'];index=r['chunk']
        if self.case!=case:self.begin(case,index,exp)
        assert exp['skill']==digest(self.card)
        assert 0<=index<=(exp['limit']+31)//32
        assert r['receipt']['executed_steps']==32*index
        frame=self.out/'plans'/f'{index:03d}.jpg'
        reply=self.out/'plans'/f'{index:03d}.host.json'
        blob=frame.read_bytes()
        assert len(blob)<(1<<20) and hashlib.sha256(blob).hexdigest()==r['sha256']
        if reply.exists():
            prev=read(reply)
            assert prev['sha256']==r['sha256'] and prev['receipt_sha']==digest(r['receipt'])
            self.case=None
            return prev['answer']
        assert index==len(self.history)
        with Image.open(io.BytesIO(blob)) as img:assert img.size==(320,240) and img.format=='JPEG'
        rejected=0;errors=[]
        for attempt in range(7):
            try:
                with budget.access():
                    if self.client is None:
                        self.session_id=time.time_ns()%100000000
                        self.client=Guided(P/self.lane/case/str(time.time_ns()),self.card,self.session)
                        if index:
                            self.client.start_episode(self.session_id,exp['task'],exp['instruction'],read(X/'protocol/rules.json')[exp['task']])
                            self.client._needs_history_replay=True
                            def recent(n):
                                raw=(self.out/'plans'/f'{n:03d}.jpg').read_bytes()
                                return dict(decision=n,camera_name='head',url='data:image/jpeg;base64,'+base64.b64encode(raw).decode(),detail='high')
                            self.client._pending_replay_images=[recent(n) for n in range(max(index-2,0),index)]
                    cli=self.client
                    a=cli.query(exp['task'],exp['instruction'],index,blob,r['receipt'],self.session_id,self.history[-6:])
                strictguide(a['guide'])
                assert cli.review and cli.prompt_hash
                break
            except Exception as e:
                kind=type(e).__name__
                errors.append(kind)
                msg=str(e).lower()
                err=next((k for k in ('workspace routing','timed out','empty','invalid','quota','rate limit','unauthorized','required','unavailable','offline','approval','completed without') if k in msg),'other')
                print('RESPONSE RETRY',self.lane,case,index,attempt+1,kind,err,flush=True)
                drop(self.client);self.client=None
                if kind in ('AssertionError','ValueError','TypeError','KeyError','JSONDecodeError'):
                    rejected+=1
                    if rejected>=5 and index:
                        a=dict(guide=None,meta=dict(model=MODEL,effort='medium',sha256=r['sha256'],errors=errors,chunk=index,skills_digest=exp['skill'],version=exp['version'],attempt=attempt+1))
                        break
                if attempt==6:raise
                time.sleep(min(15,1.5*(2**attempt)))
        if a['guide'] is not None:
            assert cli.feedback['ledger']==self.session['state']
            a['meta'].update(chunk=index,attempt=attempt+1,sha256=r['sha256'],version=exp['version'],skills_digest=exp['skill'],previous_score=previous_score(self.card),
                              instruction_sha256=cli.prompt_hash,review=cli.review,public_feedback=cli.feedback,rejected=list(self.session['rejected']),errors=errors)
            self.session['state']=st.reduce(self.session['state'],cli.review['check'],cli.review['cue'],index)
            self.session['rejected']=[]
            self.history.append(dict(chunk=index,guide=a['guide']))
        answer=dict(case=case,chunk=index,**a)
        write(reply,dict(sha256=r['sha256'],receipt_sha=digest(r['receipt']),answer=answer))
        return answer
    def complete(self,r,exp):
        case=r['case'];out=X/'episodes'/case
        ep=read(out/'episode.json')
        self.close()
        assert identity(ep)==identity(exp) and ep['checkpoint']==weights and ep['case']==case
        assert ep['instruction']==exp['instruction'] and ep['step_limit']==exp['limit']
        assert ep['success']==(ep['termination']=='SUCCESS')
        assert ep['termination']!='TIMEOUT' or ep['steps']==ep['step_limit']
        assert len(ep['chunks'])==ep['n_chunks']>0 and ep['steps']<=exp['limit']
        assert all(c['planner']['skills_digest']==exp['skill'] and c['planner']['model']==MODEL and c['chunk']==i for i,c in enumerate(ep['chunks']))
        assert (out/'trace.npz').exists() and (out/'replay.mp4').stat().st_size>500
        card=read_skill(exp['task'],exp['version'],exp['mode']!='practice')
        assert digest(card)==exp['skill']
        nxt=None
        if exp['mode']=='practice':
            t=exp['task'];v=exp['version']+1
            if (X/'skills'/t/f'v{v}/skill.json').is_file():
                assert read(X/'skills'/t/f'v{v}/skill.json')['case']==case
                updated=read_skill(t,v)
            else:
                fb=dict(task=t,success=ep['success'],steps=ep['steps'],status=ep['termination'],proof=pack(out),n_chunks=ep['n_chunks'])
                updated=review(case,fb,card,self.lane,weights)
            nxt=digest(updated)
            assert updated['version']==v and previous_score(updated)==int(ep['success'])
            if v==cap[t]:
                record(X/'skills'/t/'freeze.json',dict(task=t,version=v,digest=nxt,file_sha256=sha(X/'skills'/t/f'v{v}/skill.json'),
                          cases=[read(X/'skills'/t/f'v{i}/skill.json')['case'] for i in range(1,v+1)]))
                print('FROZEN',t,flush=True)
        receipt=dict(**identity(exp),case=case,incoming=digest(card),outgoing=nxt,score=int(ep['success']),termination=ep['termination'],steps=ep['steps'],
                    chunks=ep['n_chunks'],simulation_seconds=ep['simulation_seconds'],seconds=ep['seconds'],movie_sha=ep['movie_sha256'],record_sha=sha(out/'episode.json'))
        record(X/'receipts'/case/'result.json',receipt)
        print('COMMITTED',self.lane,case,receipt['score'],ep['steps'],flush=True)
    def work(self,r):
        kind=r['kind']
        if kind=='next':return self.pool.req(r,self.lane)
        c=r['case']
        if kind in ('done','reject'):
            with self.pool.lock:
                old=self.pool.db.execute('select reply from requests where uid=?',(r['id'],)).fetchone()
            if old:return json.loads(old[0])
        a=self.pool.check(self.lane,c)
        exp=read(X/'leases'/c/'expert.json')
        assert a==identity(exp)
        if kind=='reject':assert not exp['eligible']
        else:
            assert exp['eligible']
            if kind=='plan':return self.plan(r,exp)
            assert kind=='done'
            self.complete(r,exp)
        return self.pool.req(r,self.lane)
    def run(self):
        num=int(self.lane.split('-')[1]);index=int(self.lane.split('-')[2])
        bus.pick.slot=num+index
        d=self.loc;i=d/'in.json';o=d/'out.json'
        last=read(o)['id'] if o.exists() else None
        try:
            while not (d/'exit').exists():
                if not i.exists():time.sleep(1.5);continue
                r=read(i)
                if r['id']==last:time.sleep(.40);continue
                last=r['id']
                if self.lane in policy['cancelled_lanes']:
                    if r['kind']=='next':
                        write(o,dict(id=last,result=dict(stop=True)))
                    else:
                        assert r['case']==policy['cancelled_lanes'][self.lane]
                        write(o,dict(id=last,result={},fault='budget_reduced_no_further_actions'))
                    write(d/'budget_closed.json',dict(request=last,kind=r['kind'],time=time.time()))
                    break
                result=self.work(r)
                write(o,dict(id=last,result=result))
                if result.get('stop'):break
        except Exception as ex:
            print('FAULT',self.lane, self.case,type(ex).__name__,flush=True)
            with (P/(self.lane+'.err')).open('a') as h:traceback.print_exc(file=h)
            write(d/'fault.json',dict(request=last,error=type(ex).__name__,time=time.time()))
        finally:self.close()
def run():
    lk=(Z/'scheduler.lock').open('a')
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bus.enable()
    p=Pool(); workers={}
    print('READY',os.getpid(),len(p.ready),flush=True)
    while True:
        for d in sorted((X/'stations').iterdir(),key=lambda x:(x/'in.json').stat().st_mtime if (x/'in.json').exists() else 1.e20):
            if not re.fullmatch('rtfull-[0-9]{3}-[0-5]',d.name):continue
            if d.name in workers and workers[d.name].is_alive():continue
            if (d/'exit').exists() or (d/'fault.json').exists() or (d/'budget_closed.json').exists():continue
            if (d/'out.json').exists() and read(d/'out.json')['result'].get('stop'):continue
            h=Handler(d.name,p)
            w=threading.Thread(target=h.run,daemon=True);workers[d.name]=w;w.start()
        with p.lock:
            v=p.db.execute("select count(*) from cases where status='done'").fetchone()[0]
        if v==total_target:
            print('ALL COMMITTED',v,flush=True)
            if not any(w.is_alive() for w in workers.values()):break
        time.sleep(5)
if __name__=='__main__':
    try:run()
    finally:bus.close()
