"""One isolated Terra conversation per scored attempt."""
from pool37 import *
from rt37_jitter_eval.planner import Planner,MODEL
from rt37_jitter_eval.keypose import validate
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
        self.out=X/'episodes'/case
        record(self.out/'receipt.json',dict(**identity(exp),case=case,checkpoint=weights,instruction_sha=hashlib.sha256(exp['instruction'].encode()).hexdigest()))
        for n in range(idx):
            z=read(self.out/'plans'/f'{n:03d}.json')['answer']
            assert z['chunk']==n and z['case']==case
            self.history.append(dict(chunk=n,guide=z['guide']))
    def plan(self,r,exp):
        case=r['case'];index=r['chunk']
        if self.case!=case:self.begin(case,index,exp)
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
        rejected=0;errors=[];correction=None
        for attempt in range(7):
            try:
                with budget.access():
                    if self.client is None:
                        self.session_id=time.time_ns()%100000000
                        self.client=Planner(P/self.lane/case/str(time.time_ns()))
                        if index:
                            self.client.start_episode(self.session_id,exp['task'],exp['instruction'],read(X/'protocol/rules.json')[exp['task']])
                            self.client._needs_history_replay=True
                            def recent(n):
                                raw=(self.out/'plans'/f'{n:03d}.jpg').read_bytes()
                                return dict(decision=n,camera_name='head',url='data:image/jpeg;base64,'+base64.b64encode(raw).decode(),detail='high')
                            self.client._pending_replay_images=[recent(n) for n in range(max(index-2,0),index)]
                    cli=self.client
                    feedback=dict(r['receipt'])
                    if correction:feedback['format_error']=correction
                    a=cli.query(exp['task'],exp['instruction'],index,blob,feedback,self.session_id,self.history[-6:])
                validate(a['guide'],index,r['receipt'],r['packet'])
                assert cli.prompt_hash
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
                    if type(e) is ValueError:correction=str(e)[:110]
                    if rejected>=5 and index:
                        a=dict(guide=None,meta=dict(model=MODEL,effort='medium',sha256=r['sha256'],errors=errors,chunk=index,attempt=attempt+1))
                        break
                if attempt==6:raise
                time.sleep(min(15,1.5*(2**attempt)))
        if a['guide'] is not None:
            a['meta'].update(chunk=index,attempt=attempt+1,sha256=r['sha256'],instruction_sha256=cli.prompt_hash,errors=errors)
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
        assert all(c['planner']['model']==MODEL and c['chunk']==i and c['route'] in ('WAM','KEYPOSE') for i,c in enumerate(ep['chunks']))
        assert ep['chunks'][0]['route']=='WAM' and ep['steps']>0
        assert (out/'trace.npz').exists() and (out/'replay.mp4').stat().st_size>500
        receipt=dict(**identity(exp),case=case,direct_chunks=sum(v['route']=='KEYPOSE' for v in ep['chunks']),score=int(ep['success']),termination=ep['termination'],steps=ep['steps'],
                    chunks=ep['n_chunks'],simulation_seconds=ep['simulation_seconds'],seconds=ep['seconds'],movie_sha=ep['movie_sha256'],record_sha=sha(out/'episode.json'))
        record(X/'receipts'/case/'result.json',receipt)
        print('COMMITTED',self.lane,case,receipt['score'],ep['steps'],flush=True)
    def work(self,r):
        kind=r['kind']
        if kind=='next':return self.pool.req(r,self.lane)
        c=r['case']
        if kind=='done':
            with self.pool.lock:
                old=self.pool.db.execute('select reply from requests where uid=?',(r['id'],)).fetchone()
            if old:return json.loads(old[0])
        a=self.pool.check(self.lane,c)
        exp=read(X/'leases'/c/'expert.json')
        assert a==identity(exp)
        assert exp['eligible'] and all(exp[k]==v for k,v in specs[c].items())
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
    print('READY',os.getpid(),total_target,flush=True)
    while True:
        for d in sorted((X/'stations').iterdir(),key=lambda x:(x/'in.json').stat().st_mtime if (x/'in.json').exists() else 1.e20):
            if not re.fullmatch('rthybrid-[0-9]{3}-[0-5]',d.name):continue
            if d.name in workers and workers[d.name].is_alive():continue
            if (d/'exit').exists() or (d/'fault.json').exists():continue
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
