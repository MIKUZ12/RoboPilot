"""Deterministic assignment of frozen benchmark cases. No outcome-based selection."""
from rt37_jitter_eval.common import *
import sqlite3,threading,collections,time
Z=Path(os.environ['ZD'])
Q=Z/'pool.sqlite'
weights=read(X/'protocol/weights.json')['sha256']
specs={e['case']:e for e in read(X/'protocol/cases.json')}
total_target=len(specs)
def digest(a):
    return hashlib.sha256(json.dumps(a,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def record(path,data):
    if path.exists():assert read(path)==data,path
    else:write(path,data)
def identity(x):return {k:x[k] for k in ('mode','task','seed')}
def protocol():
    p=read(X/'protocol/protocol.json')
    assert sha(X/'protocol/cases.json')==p['cases'] and p['checkpoint']==weights
    assert sha(X/'protocol/rules.json')==p['static_checker'] and p['formal']==total_target==500
    assert collections.Counter((x['task'],x['mode']) for x in specs.values())=={(t,m):5 for t in tasks for m in ('c2c','c2r')}
    assert all(k==f"{x['mode']}/{x['task']}/seed-{x['seed']}" for k,x in specs.items())
class Pool:
    def __init__(self):
        protocol()
        self.lock=threading.RLock()
        self.db=sqlite3.connect(str(Q),check_same_thread=False,timeout=60)
        d=self.db
        d.executescript("""pragma journal_mode=WAL;
        create table if not exists cases(id text primary key,mode text,task text,seed integer,lane text,status text,ordinal integer,uid text,started real,finished real);
        create index if not exists cases_by_lane on cases(lane,status);
        create table if not exists requests(uid text primary key,reply text);
        """)
    def req(self,req,lane):
        with self.lock,self.db:
            d=self.db
            uid=req['id']
            prev=d.execute('select reply from requests where uid=?',(uid,)).fetchone()
            if prev:return json.loads(prev[0])
            if req['kind']=='next':reply=self.assign(req,lane)
            else:
                case=req['case']
                assert req['kind']=='done'
                assert d.execute("select 1 from cases where id=? and lane=? and status='running'",(case,lane)).fetchone()
                d.execute("update cases set status='done',finished=? where id=?",(time.time(),case))
                reply=dict(accepted=True)
            d.execute('insert into requests values (?,?)',(uid,json.dumps(reply)))
            return reply
    def assign(self,req,lane):
        d=self.db
        assert not d.execute("select 1 from cases where lane=? and status='running'",(lane,)).fetchone(),lane
        if (X/'stations'/lane/'retire').is_file():return dict(stop=True)
        old=d.execute("select id from cases where status='resume' order by started limit 1").fetchone()
        if old:
            d.execute("update cases set lane=?,status='running',uid=? where id=?",(lane,req['id'],old[0]))
            return specs[old[0]]
        seen={e[0] for e in d.execute("select id from cases")}
        options=[v for k,v in specs.items() if k not in seen]
        if not options:return dict(stop=True)
        counts=collections.Counter((s['task'],s['mode']) for s in options)
        live=collections.Counter(d.execute("select task,mode from cases where status='running'").fetchall())
        def rank(x):
            t=x['task'];m=x['mode'];n=counts[t,m]
            speed=1.19 if m=='c2r' else 1.
            # Include one short Clean case at startup alongside randomized and longer tasks.
            if len(seen)==0 and t=='click_bell' and m=='c2c':return 1.e9
            return (1.45 if t==req.get('prefer') else 1.)*speed*x['limit']**.8*n/(1+live[t,m])
        e=max(options,key=rank)
        d.execute('insert into cases values(?,?,?,?,?,?,?,?,?,null)',(e['case'],e['mode'],e['task'],e['seed'],lane,'running',e['ordinal'],req['id'],time.time()))
        return e
    def check(self,lane,case):
        with self.lock:
            assert self.db.execute("select 1 from cases where id=? and lane=? and status='running'",(case,lane)).fetchone(),(lane,case)
            return identity(specs[case])
