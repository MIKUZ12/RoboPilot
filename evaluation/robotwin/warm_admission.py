"""Recreate the rejected expert prefix of an already preselected scene, offline from the policy."""
from .sim import *
import gc
def prefix(mod,env,spec,previous):
    # Rejected scenes were never sent to the controller. They warm cuRobo in the
    # same order as the original feasibility check on this simulator process.
    log=X/'audit/pre_action'/spec['case']/os.environ['LANE']
    log.mkdir(exist_ok=True,parents=True)
    for z in previous:
        assert z['task']==spec['task'] and z['mode']==spec['mode'] and z['seed']<spec['seed']
        a=task_args(z['task'],mod,z['config'])
        result=dict(z)
        try:
            setup(env,a,z['seed'],z['ordinal'])
            env.play_once()
        except (mod.UnStableError,ValueError,AssertionError,IndexError,TypeError,ZeroDivisionError) as exc:
            env.close_env()
            result['exception']=type(exc).__name__
        else:
            env.close_env()
            result['expert_eligible']=bool(env.plan_success and env.check_success())
        write(log/f"expert-{z['seed']}.json",result)
        print('EXPERT-ONLY PREFIX',z['seed'],result.get('expert_eligible',None),flush=True)
        gc.collect()
def check_observation(case,obs):
    """Check a frozen pre-action observation. This function has no access to agent decisions."""
    with np.load(X/'protocol/control_starts'/case/'public.npz',allow_pickle=False) as z:
        delta=np.abs(np.asarray(z['images'],float)-np.asarray(obs['images'],float))
        info=dict(frame_mae=delta.mean(axis=(1,2,3)).tolist(),frame_max=delta.max(axis=(1,2,3)).tolist(),
                  state_gap={k:float(np.max(np.abs(z[k]-obs[k]))) for k in ('K','E','state')})
    write(X/'audit/pre_action'/case/os.environ['LANE']/'match.json',info)
    assert max(info['state_gap'].values())<=.001 and max(info['frame_mae'])<2.,info
    return info
