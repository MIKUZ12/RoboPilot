"""Reassign an original seed after an expert initialization failure before any policy action."""
from pool37 import *
import json,time,os
def repair():
    d=sqlite3.connect(str(Q),timeout=60)
    recorded=[]
    for f in sorted((X/'leases').glob('*/*/*/eligibility_failure.json')):
        c=str(f.parent.relative_to(X/'leases'))
        r=read(f); lane=r['lane'];job=lane.rsplit('-',1)[0]
        station=X/'stations'/lane
        if not (station/'exit').is_file():continue
        assert (station/'exit').read_text().strip()!='0'
        assert not r['eligible'] and all(r[k]==v for k,v in specs[c].items())
        assert not (X/'episodes'/c).exists() and not (X/'receipts'/c).exists()
        assert not (f.parent/'expert.json').exists()
        assert not (station/'fault.json').exists()
        out=X/'audit'/'pre_action'/c
        out.mkdir(exist_ok=True,parents=True)
        if len(list(out.glob('*.json')))>=2:raise RuntimeError(('requires investigation',c))
        failure=out/(lane+'.json')
        assert not failure.exists()
        record(failure,dict(**r,error='pre_action_expert',policy_calls=0,scored=False,log_sha256=sha(X/'queue'/job/lane/'worker.log')))
        with d:
            d.execute("begin immediate")
            assert d.execute("select status,lane from cases where id=?",(c,)).fetchone()==('running',lane)
            assert d.execute("update cases set status='resume' where id=? and lane=? and status='running'",(c,lane)).rowcount==1
            f.replace(out/(lane+'.raw'))
        with (Z/'known').open('a') as h:
            print(station/'exit',file=h)
            print(X/'queue'/job/'exit',file=h)
            print(X/'queue'/job/'scheduler_failure.json',file=h)
        print('REOPEN pre-policy only',c,lane,flush=True)
        recorded.append(c)
    print('TOTAL',len(recorded))
if __name__=='__main__':repair()
