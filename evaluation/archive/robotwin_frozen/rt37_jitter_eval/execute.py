"""Replay a frozen Clean case with live observations. Only env.eval_success counts."""
from .common import *
from .sim import setup,physical,difference,task_args,public
from .kinematics import project
from .film import Film
from multiprocessing.connection import Client
from PIL import Image
import io,json,os,time
import numpy as np

def trial(env,a,r,case,out,diff,obs):
    mode=r['mode']
    rejected=False
    pre=False
    start=time.monotonic()
    wrist_events=[]
    assert env.take_action_cnt==0 and not env.eval_success and int(env.step_lim)==r['limit']
    print('START',mode,case,env.step_lim,diff,r['instruction'],flush=True)
    film=Film(out,r['task'],r['seed'],r['instruction'],r['limit'])
    steps,controls,decisions=[],[],[]
    states=[obs['state']]
    xyz,uv=project(obs)
    world,pixels=[xyz],[uv]
    ok=False
    time_sim=0
    try:
        with Client(os.environ['SOCKET'],family='AF_UNIX') as client:
            client.send_bytes(json.dumps(dict(case=case,instruction=r['instruction'],limit=r['limit'])).encode())
            while env.take_action_cnt<env.step_lim and not env.eval_success:
                packet=io.BytesIO()
                from .steering import twin_motion
                measured=twin_motion(states[-33:],controls[-32:],decisions[-1],pixels[-33:]) if decisions else None
                np.savez(packet,**obs,last_executed=json.dumps(measured,allow_nan=False))
                client.send_bytes(packet.getvalue())
                if not client.poll(1410):raise TimeoutError('waiting on policy')
                ans=json.loads(client.recv_bytes())
                if ans.get('stop')=='PLANNER_ERROR':
                    rejected=True
                    break
                cmd=np.asarray(ans.pop('command'))
                assert cmd.shape==(32,16) and np.isfinite(cmd).all()
                assert ans['chunk']==len(decisions)
                if pre:
                    assert np.max(abs(cmd[0].reshape(2,8)[:,:3]-obs['state'].reshape(2,8)[:,:3]))<2e-4
                    cmd=cmd[:1]
                film.plan(ans)
                l=int(env.take_action_cnt)
                for u in cmd:
                    if env.take_action_cnt>=env.step_lim or env.eval_success:break
                    film.compose(obs['images'],pixels,int(env.take_action_cnt))
                    t=time.monotonic()
                    env.take_action(u.copy(),action_type='ee')
                    obs=public(env.get_obs())
                    for ix in (1,2):
                        wrist=obs['images'][ix]
                        sd=float(wrist.std())
                        if sd<=2:
                            if not any(q[1]==ix for q in wrist_events):Image.fromarray(wrist).save(out/f'wrist_{ix}.png')
                            wrist_events.append([int(env.take_action_cnt),ix,sd,float(wrist.mean())])
                    time_sim+=time.monotonic()-t
                    xyz,uv=project(obs)
                    assert np.isfinite(xyz).all()
                    world.append(xyz)
                    pixels.append(uv)
                    states.append(obs['state'])
                    steps.append(len(decisions))
                    controls.append(u)
                ans.update(start=l,end=int(env.take_action_cnt))
                assert ans['end']>l and ans['end']==len(controls)
                decisions.append(ans)
                print('CHUNK',case,ans['chunk'],ans['end'],ans['guide']['subtask'],flush=True)
                if pre:break
                from .rpc import started
                started(case,ans['chunk'],ans['end'])
            client.send_bytes(b'end')
        status='HOLD CHECK' if pre else ('SUCCESS' if env.eval_success else 'TIMEOUT')
        if rejected:status='PLANNER_ERROR'
        Image.fromarray(obs['images'][0]).save(out/'terminal.jpg',quality=96)
        if not decisions:raise RuntimeError("invalid initial guidance")
        film.compose(obs['images'],pixels,len(controls),finish=status)
        ok=True
    finally:film.close(ok)
    assert len(steps)+1==len(states)==len(world)==len(pixels)
    assert len(steps)==env.take_action_cnt and (rejected or pre or env.eval_success or len(steps)==r['limit'])
    np.savez_compressed(out/'trace.npz',state=states,world_tcp=world,head_xy=pixels,issued=steps,command=controls)
    info=dict(task=r['task'],seed=r['seed'],stage=mode,mode=mode,config=a['task_config'],instruction=r['instruction'],instruction_type='unseen',
              success=bool(env.eval_success),termination=status,seconds=time.monotonic()-start,
              step_limit=r['limit'],steps=len(controls),n_chunks=len(decisions),scene_max_diff=diff,
              frames=film.n,movie_sha256=sha(film.path),checkpoint=read(X/'protocol/weights.json')['sha256'],
              simulation_seconds=time_sim,chunks=decisions,wrist_events=wrist_events,case=case,skill=r['skill'],version=r['version'],lane=os.environ['LANE'])
    write(out/'episode.json',info)
    print('TERMINAL',case,status,len(steps),round(info['seconds'],1),flush=True)
