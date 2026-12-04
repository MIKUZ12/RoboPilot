"""Audit exact first-frame segmentation and tracks on Train demonstrations."""

import argparse
from pathlib import Path

from libero.libero.envs.env_wrapper import ControlEnv
import numpy as np
from PIL import Image, ImageDraw

from idm_book_data import Demo, VIEWS, write_json
from idm_book_sim import ASSETS, local_model, state8
from probe_wan_robomaster_replay import camera, geometry, overlay, project, render, segmentation
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks


def windows(data,task,root):
    episodes=[ep for k,ep in data.splits['train']['experts'] if k==task]
    bddl=ASSETS/'bddl_files/libero_10'/(data.paths[task].name.removesuffix('_demo.hdf5')+'.bddl')
    env=ControlEnv(bddl_file_name=str(bddl),use_camera_obs=False,has_offscreen_renderer=True,
                   camera_heights=128,camera_widths=128,control_freq=20,ignore_done=True)
    try:
        env.seed(173)
        env.reset()
        for ep in sorted(episodes):
            demo=Demo(ep,raw=data.paths[task])
            env.reset_from_xml_string(local_model(demo.xml))
            env.sim.reset()
            sim=env.sim
            env.set_init_state(demo.states[0])
            target,arm_ids,obj_ids,center,pads,collision=geometry(env)
            last=min(len(demo.states)-1,demo.length)
            xyz=[]
            eef=[]
            holds=[]
            pad_ids=sum(pads,[])
            for t in range(last):
                sim.set_state_from_flattened(demo.states[t+1])
                sim.forward()
                xyz.append([sim.data.geom_xpos[pad_ids].mean(axis=0),sim.data.geom_xpos[center].copy()])
                eef.append(sim.data.site_xpos[env.robots[0].eef_site_id].copy())
                contacts=[(c.geom1,c.geom2) for c in sim.data.contact[:sim.data.ncon]]
                holds.append(all(any((a in side and b in collision) or (b in side and a in collision)
                                     for a,b in contacts) for side in pads))
            uv=project(np.asarray(xyz),camera(env)).astype(np.float32)
            holds=np.asarray(holds)
            # Prefer a 16-step window with a phase transition and a visible
            # target in the exact starting state. Mark only double-pad contact.
            candidates=range(last-16)
            counts=lambda t:int(holds[t+1:t+17].sum())
            for t in sorted(candidates,key=lambda t: (abs(counts(t)-8), t)):
                if not 0<counts(t)<16:
                    break
                obs=env.set_init_state(demo.states[t+1])
                masks=segmentation(env,arm_ids,obj_ids)
                if masks.all(axis=0).any() or not masks.any(axis=(1,2)).all():
                    continue
                q=state8(obs)
                clips={k:np.ascontiguousarray(demo.images[k][t:t+17,::-1]) for k in VIEWS}
                rerendered=render(env,'agentview')
                rgb_error=float(np.abs(rerendered.astype(np.int16)-clips[VIEWS[0]][0]).mean())
                state_error=float(1000*np.linalg.norm((np.asarray(eef)-demo.proprio[:last,:3])[t:t+17],axis=1).max())
                output=f'train_task{task}_demo{ep}_t{t:03d}'
                arm_uv,obj_uv=uv[t:t+17].transpose(1,0,2)
                image=Image.new('RGB',(1024,558))
                draw=ImageDraw.Draw(image)
                draw.text((8,8),'Expert HDF5 RGB',fill='white')
                draw.text((520,8),'Matching simulator RGB + segmentation and projected tracks',fill='white')
                image.paste(Image.fromarray(clips[VIEWS[0]][0]).resize((512,512),Image.Resampling.NEAREST),(0,24))
                image.paste(overlay(rerendered,masks,arm_uv,obj_uv),(512,24))
                draw.text((8,540),'Bilateral contact on future steps '+str(np.flatnonzero(holds[t+1:t+17])+1),fill='white')
                image.save(root/(output+'.jpg'),quality=91)
                np.savez_compressed(root/(output+'.npz'),q=q,masks=masks,arm_uv=arm_uv,obj_uv=obj_uv,
                                    interacting=holds[t+1:t+17],**clips)
                return dict(task=task,episode=ep,anchor=t,target=target,geometry=output+'.npz',panel=output+'.jpg',
                            segmentation_pixels=masks.sum(axis=(1,2)).tolist(),interacting_steps=counts(t),
                            expert_vs_state_rgb_mae_u8=rgb_error,expert_vs_state_max_eef_mm=state_error,
                            first_q_xyz_error_mm=float(1000*np.linalg.norm(q[:3]-demo.proprio[t,:3])))
    finally:
        env.close()
    raise RuntimeError(f'No matched expert window in Train task {task}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    data=Tracks()
    try:
        verify_split(data)
        results=[]
        for task in (1,6,9):
            result=windows(data,task,args.root)
            results.append(result)
            print(result,flush=True)
        write_json('expert_geometry_audit.json',results,args.root)
    finally:
        data.close()
