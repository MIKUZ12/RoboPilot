"""Reserve a single assignment under the same finite pool. Requires no policy-dependent filtering."""
from pool37 import *
import os,sys,numpy as np,shutil
R=Path(os.environ['RTO'])
case=sys.argv[1]; num=int(sys.argv[2])
assert 1<=num<=999
prior=sys.argv[3:]
assert not prior or prior==['fresh'] or all(n.isdigit() for n in prior)
job='rthybrid-%03d'%num
newlane=job+'-0'
spec=specs[case]
out=X/'audit/pre_action'/case
out.mkdir(parents=True,exist_ok=True)
F=X/'leases'/case/'eligibility_failure.json'
bad=read(F)
assert not bad['eligible'] and all(bad[k]==v for k,v in spec.items())
lane=bad['lane']
assert not (X/'episodes'/case).exists() and not (X/'receipts'/case).exists()
assert not (X/'leases'/case/'expert.json').exists()
assert (X/'stations'/lane/'exit').read_text().strip()!='0'
assert not (X/'stations'/newlane).exists() and not (X/'queue'/job).exists()
old=read(R/'leases'/case/'expert.json')
assert old['eligible'] and old['plan_success'] and all(old[k]==z for k,z in spec.items())
p=R/'queue'/old['lane'].rsplit('-',1)[0]/old['lane']/'worker.log'
sequence=[s[5:].strip() for s in p.read_text(errors='ignore').splitlines()if s.startswith('OPEN ')]
prefix=[]
for k in reversed(sequence[:sequence.index(case)]):
    r=read(R/'leases'/k/'expert.json')
    if r['task']!=old['task'] or r['mode']!=old['mode'] or r['eligible'] or r['seed']>old['seed']:break
    prefix.append({i:r[i] for i in ('task','seed','mode','ordinal','config')})
prefix.reverse()
dest=X/'protocol/control_starts'/case
dest.mkdir(exist_ok=True,parents=True)
with np.load(R/'episodes'/case/'plans/000.npz',allow_pickle=False) as z:
    np.savez_compressed(dest/'public.npz',**{k:z[k]for k in ('state','K','E','images')})
s={'case':spec,'prefix':prefix,'eligibility_verified':True,'expert_record':sha(R/'leases'/case/'expert.json')}
record(dest/'reference.json',s)
precheck=prefix
if prior==['fresh']:
    precheck=[]
elif prior:
    earlier=[int(seed) for seed in prior]
    assert len(set(earlier))==len(earlier)
    precheck=[]
    original=sequence[:sequence.index(case)]
    previous_index=-1
    for i in earlier:
        # A preceding Clean development layout may only initialize the native simulator.
        # No earlier controller action, planning note or score enters this worker.
        stage='practice' if 3000000<=i<=3000002 else spec['mode']
        key=f"{stage}/{spec['task']}/seed-{i}"
        pos=original.index(key)
        assert previous_index<pos
        previous_index=pos
        exp=read(R/'leases'/key/'expert.json')
        assert exp['case']==key and exp['config']==old['config'] and exp['task']==spec['task']
        exp['mode']=spec['mode']
        precheck.append({q:exp[q] for q in ('task','seed','mode','ordinal','config')})
record(out/newlane/'prefix.json', dict(inputs=precheck,checked_only=True,model_calls=0))
worker=X/f'worker_recheck_{num}'
src=Path(__file__).resolve().parent
worker.mkdir()
shutil.copytree(src/'rt37_jitter_eval',worker/'rt37_jitter_eval')
for fname in ['worker.sh','simulator_env.sh']:shutil.copy(src/fname,worker/fname)
shutil.copyfile(src/'warm_admission.py',worker/'rt37_jitter_eval/warm_admission.py')
f=worker/'rt37_jitter_eval/lane.py'
t=f.read_text()
t=t.replace('    a=task_args(task,mod,cfg)',"""    from .warm_admission import prefix,check_observation
    doc=read(X/'protocol'/'control_starts'/case/'reference.json')
    assert doc['case']==spec
    prefix(mod,env,spec,doc['prefix'])
    a=task_args(task,mod,cfg)""")
t=t.replace("        write(path.with_name('eligibility_failure.json'),r)","""        write(path.with_name('eligibility_failure.json'),r)
        setup(env,a,seed,idx)
        if 'plan_success' in r:check_observation(case,public(env.get_obs()))""")
t=t.replace('    out=X/\'episodes\'/case','    check_observation(case,obs)\n    out=X/\'episodes\'/case')
t=t.replace("        spec=call('next',prefer=task)","        spec=call('next',prefer=task) if last_count else read(X/'stations'/os.environ['LANE']/'assigned.json')")
if prior:
    t=t.replace("prefix(mod,env,spec,doc['prefix'])", "prefix(mod,env,spec,"+repr(precheck)+")")
assert t.count('check_observation(')==2 and 'assigned.json' in t
compile(t,str(f),'exec')
f.write_text(t)
record(X/'stations'/newlane/'assigned.json',spec)
(X/'stations'/newlane/'retire').touch()
with sqlite3.connect(str(Q),timeout=60) as db:
    db.execute('begin immediate')
    assert db.execute("select status,lane from cases where id=?",(case,)).fetchone()==('running',lane)
    assert db.execute("update cases set lane=?,uid=? where id=? and lane=? and status='running'",(newlane,'pre-action-'+newlane,case,lane)).rowcount==1
    record(out/(lane+'.json'),dict(**bad,error='pre_action_expert',policy_calls=0,scored=False,log_sha256=sha(X/'queue'/lane.rsplit('-',1)[0]/lane/'worker.log')))
    F.replace(out/(lane+'.raw'))
with (Z/'known').open('a') as h:
    for x in [X/'stations'/lane/'exit',X/'queue'/lane.rsplit('-',1)[0]/'exit',X/'queue'/lane.rsplit('-',1)[0]/'scheduler_failure.json']:print(x,file=h)
print('Reserved',case,newlane,len(precheck),'prior expert-only scenes')
