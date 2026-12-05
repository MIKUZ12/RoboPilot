"""Matched local A/B/C evaluation and locked long Oracle-switch rollouts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import h5py
import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from open_wam.integrations.libero_rollout import LIBERO_ROLLOUT_VIEW_KEYS,extract_libero_rollout_observation
from evaluate_wan_v1 import write_video
from eval_wan_robomaster_v0_closed import make_env, ClosedStart, state8
from v05_oracle_trajectory_scheduler import PhysicalEvidence,stable,placed
from idm_book_data import Demo,VIEWS
from idm_book_policy import FrozenIDM
from wan_action_physics_exact import Window,score
from wan_v2_network import build
from wan_v2_runtime import LocalRuntime,Operation,OracleMask
from wan_v2_train_geometry import xml_camera
from wan_v2_val_intents import FROZEN


def load_model(out,step,dev):
    cfg,pipe,v,a=build(out,dev)
    d=out/'training'/f'step_{step:04d}'
    pack=torch.load(d/'video.pt',weights_only=True,mmap=True,map_location='cpu')
    dest={k:p for k,p in v.named_parameters() if p.requires_grad}
    assert dest.keys()==pack['video'].keys() and pack['step']==step
    with torch.no_grad():
        for k,p in dest.items():p.copy_(pack['video'][k])
    state={'action':a.state_dict()};dcp.load(state,checkpoint_id=d/'action');a.load_state_dict(state['action'],strict=True)
    return LocalRuntime(cfg,pipe,v.eval(),a.eval())


def current_views(obs):
    x=extract_libero_rollout_observation(obs)
    return [x[k] for k in LIBERO_ROLLOUT_VIEW_KEYS]


def local(runtime,idm,case,entry,folder):
    folder.mkdir(parents=True,exist_ok=False);ref=Path(entry['registration'])
    assert sha256(ref.read_bytes()).hexdigest()==entry['registration_sha256']
    saved=json.loads(ref.read_text());env=make_env(case)
    try:
        demo=Demo(case['demo'],raw=Path(case['hdf5']))
        w=Window(env,case,demo,saved)
        assert w.valid and w.registration['manifest_arrays_sha256']==saved['manifest_arrays_sha256']
        op=Operation.from_record(entry['operation'])
        current=np.split(w.rgb,2,axis=1)
        commands,z,gen=runtime.predict(current,w.q,w.mask[1],xml_camera(demo.xml),op)
        clip={k:v for k,v in zip(VIEWS,np.split(w.refs['rgb'],2,axis=2),strict=True)}
        now={k:v[0,::-1] for k,v in clip.items()}
        native=idm.encode(now,{k:v[1:1,::-1] for k,v in clip.items()})
        truth=idm.encode(now,{k:v[1:,::-1] for k,v in clip.items()})
        assert native.shape==(1,48,1,8,16) and truth.shape==z.shape==(1,48,5,8,16)
        assert runtime.pipe.visual_tower.frontend.latent_space_identity==idm.assets.latent_space_identity
        controls={'A':commands,'B':idm.infer(torch.cat((native,z[:,:,1:].to(native)),2),w.q,'A'),
                  'C':idm.infer(truth,w.q,'A'),'GT':w.gt}
        results={};frames=[w.refs['rgb'],gen]
        for label,cmd in controls.items():
            ex=w.execute(cmd)
            if label=='GT':assert np.array_equal(ex['rgb'],w.refs['rgb']) and np.array_equal(ex['xyz'],w.refs['xyz'])
            else:frames.append(ex['rgb'])
            if label=='A':base_execution=ex
            results[label]={str(n):score(w,cmd,ex,n) for n in (8,16)}
        from wan_v2_counterfactual import measure
        measure(runtime,w,op,xml_camera(demo.xml),folder,commands,gen,base_execution)
        write_video(folder/'GT_generated_A_B_C.mp4',np.concatenate(frames,axis=1))
        (folder/'metrics.json').write_text(json.dumps(dict(stage=entry['stage'],scores=results,mask='Perception-Oracle Mask')))
    finally:env.close()


def long(runtime,case,ops,folder):
    folder.mkdir(parents=True,exist_ok=False);env=make_env(case)
    try:
        start=ClosedStart(env,case);obs=start.restore(env)
        with h5py.File(case['hdf5']) as f:calibration=xml_camera(f[f"data/demo_{case['demo']}"].attrs['model_file'])
        provider=OracleMask(env.sim)
        tr=PhysicalEvidence(env,book=case['task']==9);active=0;steps=0;chunk=0;snapshots=[]
        generated=[];real=[];switches=[];total_model=0.;begin=time.monotonic();success=False
        while steps<case['horizon'] and not success:
            op=Operation.from_record(ops[active])
            views=current_views(obs);q=state8(obs)
            t=time.monotonic()
            commands,_,frames=runtime.predict(views,q,provider.mask(op.object_id),calibration,op,173+2*chunk)
            total_model+=time.monotonic()-t
            begin_step=steps
            for cmd in commands[:case['horizon']-steps]:
                obs,_=tr.execute(np.clip(cmd,-1,1));steps+=1
                success=bool(env.check_success())
                real.append(np.concatenate(current_views(obs),axis=1))
                if success:break
            generated.extend(frames[1:steps-begin_step+1])
            # Only the independent phase switch consults the real grasp or native release evidence.
            if ops[active]['operation']=='Pick':
                complete=stable(tr.rows,op.object_id) and tr.rows[-1]['targets'][op.object_id]['lift']
            else:complete=placed(tr.rows,op.object_id,tr)
            if complete:
                if not switches or switches[-1]['intent']!=active:switches.append(dict(step=steps,intent=active,object=op.object_id))
                if active+1<len(ops):active+=1
            snapshots.append(dict(t=begin_step,terminal=op.terminal,object=op.object_id,completed=bool(complete)))
            chunk+=1
        write_video(folder/'generated_vs_real.mp4',np.concatenate((generated,real),axis=1))
        (folder/'metrics.json').write_text(json.dumps(dict(success=success,first_object_completed=any(x['intent']==1 for x in switches),
             steps=steps,switches=switches,chunks=snapshots,rows=tr.rows,model_seconds=total_model,elapsed_s=time.monotonic()-begin,
             mode='Diagnostic Oracle-switch + Perception-Oracle Mask'),default=lambda v:np.asarray(v).tolist()))
    finally:env.close()


def main(out,step,mode,rank,world):
    runtime=load_model(out,step,torch.device('cuda'))
    cases=json.loads((FROZEN/'manifest.json').read_text())['cases']
    folder=out/f'eval_{step:04d}'/mode
    if mode=='local':
        idm=FrozenIDM()
        for i,r in enumerate(json.loads((out/'local44.json').read_text())):
            if i%world==rank:
                c=next(c for c in cases if (c['task'],c['demo'])==(r['task'],r['demo']))
                local(runtime,idm,c,r,folder/f'{i:02d}')
    else:
        pairs=json.loads((out/'Val-v2-spatial.json').read_text())['pairs']
        for i,(c,p) in enumerate(zip(cases,pairs,strict=True)):
            assert all(p[k]==c[k] for k in ('task','demo','kind','horizon'))
            for b,ops in enumerate(p['branches']):
                if (i*2+b)%world==rank:long(runtime,c,ops,folder/c['kind']/f"{c['task']}_{c['demo']}"/str(b))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);parser.add_argument('step',type=int)
    parser.add_argument('mode',choices=['local','long']);parser.add_argument('rank',type=int);parser.add_argument('world',type=int)
    p=parser.parse_args();main(p.out,p.step,p.mode,p.rank,p.world)
