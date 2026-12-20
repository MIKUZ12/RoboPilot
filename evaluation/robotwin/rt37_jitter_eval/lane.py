"""Persistent native simulator. Public policy process receives no expert trace or checker state."""
from .sim import *
from .rpc import call
from .execute import trial
import gc,contextlib
def episode(mod,env,spec):
    task=spec['task']; seed=spec['seed']; case=spec['case']
    cfg='demo_randomized' if spec['mode']=='c2r' else 'demo_clean'
    if cfg=='demo_randomized':
        z=X/'assets/background_texture'
        target=Path(os.environ['TMPBASE'])/'background_texture'
        assert (z/'complete.json').is_file()
        if not (target/'complete.json').is_file():
            import fcntl,shutil
            target.mkdir(exist_ok=True)
            with (target/'copy.lock').open('a') as lf:
                fcntl.flock(lf,fcntl.LOCK_EX)
                if not (target/'complete.json').is_file():
                    shutil.copytree(z/'unseen',target/'unseen',dirs_exist_ok=True)
                    index=read(z/'complete.json')['unseen']
                    assert len(index)==len(list((target/'unseen').iterdir()))==1000
                    assert all(sha(target/'unseen'/k)==v['sha256'] for k,v in index.items())
                    write(target/'complete.json',dict(verified=sha(z/'complete.json')))
    a=task_args(task,mod,cfg)
    idx=spec['ordinal']
    t=time.monotonic()
    r=dict(**spec,eligible=False,config=cfg,lane=os.environ['LANE'])
    path=X/'leases'/case/'expert.json'
    phase='setup'
    try:
        setup(env,a,seed,idx)
        state=physical(env)
        if cfg=='demo_randomized':
            assert env._rp_bounds is not None
            r.update(clutter_bounds=env._rp_bounds,clutter_ids=copy.deepcopy(env.record_cluttered_objects))
            r['texture_ids']=[env.wall_texture,env.table_texture]
        phase='play_once'
        data=env.play_once()
    except mod.UnStableError as e:
        env.close_env()
        r.update(unstable=str(e))
    except Exception as e:
        if phase!='play_once' or not isinstance(e,(ValueError,AssertionError,IndexError,TypeError,ZeroDivisionError)):raise
        traceback.print_exc()
        env.close_env()
        r.update(exception=type(e).__name__,detail=str(e)[:300])
    else:
        env.close_env()
        r['plan_success']=bool(env.plan_success)
        r['eligible']=bool(env.plan_success and env.check_success())
    r['seconds']=time.monotonic()-t
    if not r['eligible']:
        write(path.with_name('eligibility_failure.json'),r)
        raise AssertionError(('preselected seed expert failure',case))
    setup(env,a,seed,idx)
    text=pick_instructions(mod,task,data['info'])
    r['language_draw_matched']=(text==spec['instruction'])
    text=spec['instruction']
    assert int(env.step_lim)==spec['limit']
    env.set_instruction(instruction=text)
    if cfg=='demo_randomized':
        assert env._rp_bounds==r['clutter_bounds'] and env.record_cluttered_objects==r['clutter_ids']
        assert [env.wall_texture,env.table_texture]==r['texture_ids']
        r['clutter_match']=True
    diff=difference(state,physical(env))
    r.update(instruction=text,limit=int(env.step_lim),reset_max_abs=diff)
    if path.exists():
        prev=read(path)
        assert (prev['instruction'],prev['limit'])==(text,r['limit'])
    else:write(path,r)
    assert diff<=1.e-3,('replay scene drift',case,diff)
    obs=public(env.get_obs())
    out=X/'episodes'/case
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'episode.json').exists()
    trial(env,a,r,case,out,diff,obs)
    env.close_env(clear_cache=((idx+2)%a['clear_cache_freq']==0))
    env.test_num+=1
    call('done',case=case)
    return True
def main():
    mod=bootstrap()
    task=env=None
    import torch
    def quiet():
        # Keep native progress bars out of long-term logs.
        orig=__import__('builtins').print
        def fn(*a,**kw):
            if kw.get('end')=='\r' or (a and isinstance(a[0],str) and '\r' in a[0]):return
            orig(*a,**kw)
        __import__('builtins').print=fn
    quiet()
    print('SIM READY',os.environ['LANE'],flush=True)
    last_count=0
    while True:
        spec=call('next',prefer=task)
        if spec.get('stop'):break
        if spec.get('wait'):
            time.sleep(spec['wait'])
            continue
        if task!=spec['task']:
            del env
            gc.collect()
            torch.cuda.empty_cache()
            task=spec['task']
            assert task in tasks
            env=mod.class_decorator(task)
            env.suc=env.test_num=0
        print('OPEN',spec['case'],flush=True)
        episode(mod,env,spec)
        gc.collect()
        last_count+=1
        free,total=torch.cuda.mem_get_info()
        if free<5*1024**3 or last_count>=36:
            # Transiently drain this actor at a completed scenario boundary.
            print('SIM REFRESH',last_count,free,flush=True)
            return 72
        print('GPU',tuple(round(v/1024**3,2) for v in torch.cuda.mem_get_info()),flush=True)
    from multiprocessing.connection import Client
    with Client(os.environ['SOCKET'],family='AF_UNIX') as c:c.send_bytes(b'shutdown')
if __name__=='__main__':sys.exit(main())
