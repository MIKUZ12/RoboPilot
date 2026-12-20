"""Re-test feasibility of a previously verified seed under the native solver. No calls to the policy."""
from pathlib import Path
import os,sys,json
x=Path(os.environ['ZR'])
n=int(sys.argv[1])
lane=f'rthybrid-{n:03d}-0'
spec=json.loads((x/'stations'/lane/'assigned.json').read_text())
assert not (x/'queue'/lane.rsplit('-',1)[0]).exists()
assert not (x/'episodes'/spec['case']).exists()
assert len(list((x/'audit/pre_action'/spec['case']).glob('rthybrid-*.json')))>=2
assert not (x/'receipts'/spec['case']).exists()
assert not (x/'leases'/spec['case']/'expert.json').exists()
directory=x/f'worker_recheck_{n}'/'rt37_jitter_eval'
file=directory/'lane.py'
src=file.read_text()
src=src.replace('def episode(mod,env,spec):','def episode(mod,env,spec,admission=0):')
lines=[l for l in src.splitlines() if l.startswith('    prefix(mod,env,spec,')]
assert len(lines)==1
src=src.replace(lines[0],"    # Use a fresh process for the admission check.")
key="    if not r['eligible']:\n"
assert src.count(key)==1
src=src.replace(key,"""    if not r['eligible'] and admission < 7:
        assert not (X/'episodes'/case).exists() and not (X/'receipts'/case).exists()
        assert not path.exists() and doc['eligibility_verified']
        assert phase=='play_once'
        setup(env,a,seed,idx)
        delta=difference(state,physical(env))
        info=check_observation(case,public(env.get_obs()))
        assert delta<=.001 and max(info['frame_max'])==0
        env.close_env()
        write(X/'audit/pre_action'/case/os.environ['LANE']/f'precheck-{admission}.json',
              dict(**r,reset_difference=delta,compare=info,scored=False,policy_calls=0))
        print('RETRY PRE-ACTION EXPERT',case,admission,flush=True)
        gc.collect()
        return episode(mod,env,spec,admission+1)
    if not r['eligible']:
""")
assert src.count('RETRY PRE-ACTION EXPERT')==1
compile(src,str(file),'exec')
file.write_text(src)
print('isolated admission, match required before any action',lane,spec['case'])
