"""Ordered assignment and exact-count first-valid admission. No policy outcome influences assignment."""
from rt37_jitter_eval.common import *
from review import read_skill,digest,record
import sqlite3,threading,collections,time,yaml
Z=Path(os.environ['ZD'])
Q=Z/'pool.sqlite'
weights=read(X/'protocol/weights.json')['sha256']
limits=yaml.safe_load((T/'RoboTwin/task_config/_eval_step_limit.yml').read_text())
assert set(tasks)==set(limits)
initial={k:3000000 if k=='practice' else 100000 for k in ['practice','c2c','c2r']}
targets=dict(practice=3,c2c=5,c2r=5)
policy=read(X/'protocol/budget.json')
cap=policy['practice_by_task']
total_target=policy['formal']+sum(cap.values())
def limit(m,t):return cap[t] if m=='practice' else 5
def protocol():
    v=read(X/'protocol/protocol.json')
    assert v['checkpoint']==weights and v['practice_by_task']==cap and v['per_task']['c2c']==v['per_task']['c2r']==5
    assert set(cap)==set(tasks) and all(1<=a<=3 for a in cap.values())
    assert total_target==policy['formal']+policy['practice']==500+policy['practice']
class Pool:
    def __init__(self):
        protocol()
        self.lock=threading.RLock()
        self.db=sqlite3.connect(str(Q),check_same_thread=False,timeout=60)
        d=self.db
        d.executescript("""pragma journal_mode=WAL;
        create table if not exists cases(id text primary key,mode text,task text,seed integer,lane text,status text,ordinal integer,skill text,version integer,uid text,started real,finished real);
        create index if not exists cases_by_lane on cases(lane,status);
        create index if not exists cases_by_mode on cases(mode,task,status);
        create table if not exists requests(uid text primary key,reply text);
        """)
        self.ready=set(k for k in tasks if (X/'skills'/k/'freeze.json').exists())
        self.c2r=False
    def req(self,req,lane):
        with self.lock,self.db:
            d=self.db
            uid=req['id']
            prev=d.execute('select reply from requests where uid=?',(uid,)).fetchone()
            if prev:return json.loads(prev[0])
            if req['kind']=='next':
                reply=self.assign(req,lane)
            else:
                case=req['case']
                st='rejected' if req['kind']=='reject' else 'done'
                assert req['kind'] in ('done','reject')
                r=d.execute('select mode,task,status from cases where id=? and lane=?',(case,lane)).fetchone()
                assert r and r[2] in (st,'running'),(r,st)
                d.execute('update cases set status=?,finished=? where id=?',(st,time.time(),case))
                if r[0]=='practice' and (X/'skills'/r[1]/'freeze.json').exists():self.ready.add(r[1])
                reply=dict(accepted=True)
            if 'wait' not in reply:d.execute('insert into requests values (?,?)',(uid,json.dumps(reply)))
            return reply
    def assign(self,req,lane):
        d=self.db
        assert not d.execute("select 1 from cases where lane=? and status='running'",(lane,)).fetchone(),lane
        if (X/'stations'/lane/'retire').is_file():return dict(stop=True)
        old=d.execute("select id,mode,task,seed,ordinal,skill,version from cases where status='resume' order by started limit 1").fetchone()
        if old:
            c,mo,ta,seed,idx,skill,n=old
            d.execute("update cases set lane=?,status='running',uid=? where id=?",(lane,req['id'],c))
            return dict(case=c,task=ta,mode=mo,seed=seed,ordinal=idx,version=n,skill=skill)
        preferred=req.get('prefer')
        counts=collections.defaultdict(collections.Counter)
        for m,t,s,n in d.execute("select mode,task,status,count(*) from cases where status!='excluded' group by mode,task,status"):
            counts[m,t][s]=n
        if not self.c2r:self.c2r=(X/'assets/background_texture/complete.json').is_file()
        opts=[];left=0;assigned=0
        for m in targets:
            for t in tasks:
                x=counts[m,t]
                available=limit(m,t)-x['done']-x['running']
                assert available>=0
                left+=limit(m,t)-x['done'];assigned+=x['running']
                if not available or (m=='c2r' and not self.c2r):continue
                if m=='practice':
                    if x['running']:continue
                    score=1e8+(2e6 if preferred==t else 0)+limits[t]*available
                    # Include a short task in the first cohort to exercise the review handoff.
                    if t=='click_bell' and not x['done']:score+=1e6
                else:
                    if t not in self.ready:continue
                    # Parallelize long tasks. Reuse loaded robot planners when possible.
                    cost=limits[t]**.85*(available+0.5*x['running'])*(1.15 if m=='c2r' else 1.)
                    score=cost/(1+x['running'])*(1.38 if t==preferred else 1.)
                opts.append((score,m,t))
        if not opts:
            if left==assigned or not left:return dict(stop=True)
            return dict(wait=22)
        _,m,t=max(opts)
        x=counts[m,t]
        seed=initial[m]+sum(x.values())
        idx=x['done']+x['running']
        n=idx if m=='practice' else cap[t]
        card=read_skill(t,n,m!='practice')
        skill=digest(card)
        case=f'{m}/{t}/seed-{seed}'
        d.execute('insert into cases values(?,?,?,?,?,?,?,?,?,?,?,null)',(case,m,t,seed,lane,'running',idx,skill,n,req['id'],time.time()))
        return dict(case=case,task=t,mode=m,seed=seed,ordinal=idx,version=n,skill=skill)
    def check(self,lane,case):
        with self.lock:
            x=self.db.execute("select mode,task,seed,skill,version from cases where id=? and lane=? and status='running'",(case,lane)).fetchone()
            assert x,(lane,case)
            return dict(zip(('mode','task','seed','skill','version'),x))
