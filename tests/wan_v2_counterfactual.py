"""State-matched MOVE, terminal GRIP, OBJ and sketch-robustness intervention logging."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from wan_v2_train_geometry import pad_positions,project
from wan_v2_spatial import path_features
from evaluate_wan_v1 import write_video


def variants(op,uv,target_masks):
    path=np.asarray(op.path)
    v=np.gradient(path,axis=0);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    normal=v[:,[1,0]]*[-1,1]
    s=np.linspace(0,1,len(path));w=np.sin(np.pi*s)**2
    def deform(label,shift,weight):
        curve=path+normal*weight[:,None]*shift
        if ((curve>=0)&(curve<=127)).all():
            yield label,replace(op,path=tuple(map(tuple,path_features(curve)[:,:2]*127)))
    for label,amount in [('light',2.),('moderate',4.5),('MOVE_left',-6.),('MOVE_right',6.)]:
        yield from deform(label,amount,w)
    yield from deform('endpoint',1.,s**2)
    yield 'GRIP_OPEN',replace(op,terminal='OPEN')
    yield 'GRIP_CLOSE',replace(op,terminal='CLOSE')
    for obj,mask in target_masks.items():
        if obj!=op.object_id and mask.any():
            yield 'OBJ_swap',replace(op,object_id=obj);break


def measure(runtime,w,operation,camera,folder,base_commands,base_generated,base_execution):
    views=np.split(w.rgb,2,axis=1)
    # Use instance masks from the registered anchor render. Each execution still
    # restores a fresh simulator and verifies its state, RGB, proprio and objects.
    masks=w.anchor_object_masks
    assert np.array_equal(masks[operation.object_id],w.mask[1])
    def metrics(commands,ex,target):
        xyz=ex['xyz'];uv=project(xyz,*camera)[0]
        return dict(real_xyz=xyz.tolist(),real_uv=uv.tolist(),gripper=commands[:,-1].tolist(),
                    width_mm=[r['finger_width_m']*1000 for r in ex['rows']],
                    first_target_contact=next((r['t'] for r in ex['rows'] if r['targets'][target]['touch']),None),
                    collision_peak_n=max(r['peak_n'] for r in ex['rows']))
    results={'exact':metrics(base_commands,base_execution,operation.object_id)}
    p0=project(pad_positions(w.q).mean(0),*camera)[0]
    for label,op in variants(operation,p0,masks):
        commands,_,generated=runtime.predict(views,w.q,masks[op.object_id],camera,op,173)
        execution=w.execute(commands)
        results[label]=dict(**metrics(commands,execution,op.object_id),object=op.object_id,terminal=op.terminal,
                            path=np.asarray(op.path).tolist(),generated_vs_exact_rgb_mae=np.abs(generated.astype(float)-base_generated).mean((0,1,2)).tolist())
        write_video(folder/(label+'.mp4'),np.concatenate((generated,execution['rgb']),axis=1))
    if all(k in results for k in ('MOVE_left','MOVE_right')):
        a,b=(results[k] for k in ('MOVE_left','MOVE_right'))
        real=np.asarray(b['real_uv'])-a['real_uv'];target=np.asarray(b['path'])-a['path']
        path=np.asarray(operation.path)
        # Spatial correspondences by reference arc position, without assigning a target speed.
        ar=np.asarray(a['real_uv']);br=np.asarray(b['real_uv'])
        nearest=np.linalg.norm(((ar+br)*.5)[:,None,:]-path[None],axis=-1).argmin(1)
        expected=target[nearest];signed=(real*expected).sum(1)/np.linalg.norm(expected,axis=1).clip(1e-8)
        valid=np.linalg.norm(expected,axis=1)>1
        results['paired_MOVE']=dict(valid_steps=int(valid.sum()),signed_response_pixels=signed[valid].tolist(),
                                    max_world_separation_cm=float(100*np.linalg.norm(np.subtract(b['real_xyz'],a['real_xyz']),axis=1).max()))
    if 'GRIP_OPEN' in results and 'GRIP_CLOSE' in results:
        a,b=results['GRIP_OPEN'],results['GRIP_CLOSE']
        results['paired_GRIP']=dict(mean_command_close_minus_open=float(np.subtract(b['gripper'],a['gripper']).mean()),
                                    endpoint_width_close_minus_open_mm=b['width_mm'][-1]-a['width_mm'][-1])
    (folder/'interventions.json').write_text(json.dumps(results))
