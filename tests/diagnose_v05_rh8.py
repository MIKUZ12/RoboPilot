"""Real four-chunk Val smoke for native partial commit, with no training."""
import json,sys
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
import eval_v05_oracle_scheduler as oracle
from v05_oracle_trajectory_scheduler import Scheduler,PhysicalEvidence,RULES
ev=oracle.ev
base=ev.ROOT/'experiments/wan-robomaster-v0-fm-j7pJHGPN'
post=ev.ROOT/'experiments/wan-robomaster-v05-post-CKrP667S'
old=ev.ROOT/'experiments/wan-robomaster-v05-oracle-scheduler-ecSUD8QO'

def model_for(out):
    m=ev.Model(out,'cuda:0','cuda:0')
    assert m.restore(post/'checkpoint_2000.pt')==2000
    m.mod.eval().requires_grad_(False)
    m.pipe.eval().requires_grad_(False)
    return m

def eight_request(factory):
    def make(*a,**kw):
        pl,req=factory(*a,**kw)
        pl.options=replace(pl.options,execute_action_steps=8)
        return pl,req
    return make

def smoke(out):
    c=next(c for c in ev.lockfile(base) if (c['kind'],c['task'],c['demo'])==('order',4,7))
    p=oracle.read_plan(c,0)
    env=ev.make_env({**c,'bddl':str(oracle.mirror(c['bddl']))})
    try:
        start=ev.ClosedStart(env,c)
        m=model_for(out/'smoke_load')
        obs=ev.extract_libero_rollout_observation(start.restore(env))
        geometry=ev.Geometry(env)
        scheduler=Scheduler(c,p,None)
        evidence=PhysicalEvidence(env)
        scheduler.attach(evidence)
        with patch.dict(RULES,failed_grasp_blocks=6),patch.object(ev.native,'SEED',173),patch.object(ev.native,'OUT',out):
            pl,req=eight_request(ev.native.first_request)(m.rt,m.comp,c['demo'],'empty',obs,task_id=4)
            original=pl.artifacts.event
            events=[]
            def capture(index,phase,**kw):
                if phase in ('packed_history_warmup','video_action_composition_packed_history_warmup'):
                    events.append(dict(index=index,phase=phase,**kw))
                    for k,v in dict(real_obs_frames=8,real_latent_frames=2,committed_frame_count=2,appended_action_tokens=8,
                            dropped_pred_latent_frames=4,dropped_pred_action_tokens=16).items():assert kw[k]==v,(phase,k,kw)
                    assert kw['committed_frame_start']==1+index*2 and kw['committed_frame_end']==3+index*2
                return original(index,phase,**kw)
            pl.artifacts.event=capture
            rows=[]
            for k,t in enumerate(range(0,32,8)):
                signal,_=scheduler.condition(m,geometry,p,t,ev.camera(env))
                pred,_,rec,_=ev.generate(m,signal,ev.first_latent(m,obs),pl,req)
                span=pred.session.speculative_span
                assert span.start_frame==1+2*k and span.frame_count==4
                assert list(rec['pred'].shape)==[1,48,4,8,16] and len(pred.steps)==8
                observations=[obs]; actions=[]
                for step in pred.steps:
                    a=np.clip(step.raw_action,-1,1)
                    after,_=evidence.execute(a)
                    obs=ev.extract_libero_rollout_observation(after)
                    observations.append(obs);actions.append(a)
                    pl.artifacts.executed(a,obs,timestep=t+len(actions),terminal=False,success=False)
                rows.append(dict(t=t,shape=list(rec['pred'].shape),start=span.start_frame,hook_calls=300,issued=len(actions)))
                req=ev.PlannerRequest(pred.session,tuple(observations),tuple(actions),t,t+8,True,'val',k+1)
            pl.observe(req)
            assert len(events)==8
            (out/'rh8_smoke.json').write_text(json.dumps(dict(blocks=rows,commits=events,peak_GiB=torch.cuda.max_memory_reserved()/2**30),indent=2))
    finally:env.close()
if __name__=='__main__':smoke(Path(sys.argv[1]))
