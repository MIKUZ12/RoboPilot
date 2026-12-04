"""Build the official RoboMaster inputs and measure the camera/OSC axes on Val demo 14."""
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from robosuite.utils.camera_utils import get_camera_segmentation, get_real_depth_map

from idm_book_data import Demo, ROOT, write_json
from idm_book_sim import ContactTrace, make_env, start_demo

BASE = ROOT/'experiments/idm-asymmetric-r1'
ROOT_OUT = BASE/'val_geometry_generation'
INFO = ROOT_OUT/'conditions'
OUT = ROOT_OUT/'robomaster/input'
P = 'demo14'
W, H = 640, 480
S = 128

def read(path):
    return json.loads(path.read_text())

def mask_resize(mask):
    return np.array(Image.fromarray(mask).resize((W,H), Image.Resampling.NEAREST))

def run():
    locked = read(BASE/'zero_diagnosis/panel/independent_val.json')
    assert (9,14) in {(r['task'],r['episode']) for r in locked['windows']}
    INFO.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    demo = Demo(14)
    env = make_env()
    refs = BASE/'val_causal_v2/handoff/expert'
    old = read(refs/'sim_14_expert.json')
    contact = read(refs/'contact_14_expert.json')['per_control']
    try:
        start_demo(env,demo)
        env.step(demo.actions[0])
        env.set_init_state(demo.states[1])
        sim = env.sim
        cam_id = sim.model.camera_name2id('agentview')
        r = sim.data.cam_xmat[cam_id].reshape(3,3).copy()
        camera = sim.data.cam_xpos[cam_id].copy()
        right, down, depth = r[:,0], -r[:,1], -r[:,2]
        f = S/2/np.tan(np.deg2rad(sim.model.cam_fovy[cam_id])/2)
        c = (S-1)/2
        ctrl = env.robots[0].controller
        moves = []
        for axis in range(3):
            a = np.zeros(6); a[axis] = 1.
            ctrl.set_goal(a)
            moves.append((ctrl.goal_pos-ctrl.ee_pos).tolist())
        assert np.allclose(moves,0.05*np.eye(3))
        ctrl.set_goal(np.zeros(6))
        geometry=dict(episode=14,t=0,camera_name='agentview',position_world_m=camera.tolist(),
            rotation_local_to_world_MuJoCo=r.tolist(),image_right_world=right.tolist(),
            image_up_world=(-down).tolist(),image_down_world=down.tolist(),depth_forward_world=depth.tolist(),
            signed_cosines_world_xyz=depth.tolist(),angles_degrees_to_positive_world_xyz=np.rad2deg(np.arccos(depth.clip(-1,1))).tolist(),
            fovy_degrees=float(sim.model.cam_fovy[cam_id]),focal_px_128=float(f),pixel_center_128=c,
            convention='Upright RGB. Camera-to-scene is local -Z, image right local +X, up local +Y; the three columns of cam_xmat are world coordinates of local camera +X,+Y,+Z.',
            OSC_type=ctrl.name,delta=bool(ctrl.use_delta),plus_unit_xyz_actions_goal_minus_world_ee_m=moves,
            osc_input_min=ctrl.input_min.tolist(),osc_input_max=ctrl.input_max.tolist(),osc_output_min=ctrl.output_min.tolist(),osc_output_max=ctrl.output_max.tolist())
        write_json('geometry.json',geometry,INFO)
        print('GEOMETRY',geometry,flush=True)

        seg = get_camera_segmentation(sim,'agentview',S,S)
        rgb, depth_map = sim.render(camera_name='agentview',height=S,width=S,depth=True)
        rgb = rgb[::-1]
        depth_map = get_real_depth_map(sim,depth_map[::-1])
        trace = ContactTrace(env)
        typ,idx = seg[...,0],seg[...,1]
        geom = typ==int(mujoco.mjtObj.mjOBJ_GEOM)
        geom_names=[sim.model.body_id2name(int(b)) or '' for b in sim.model.geom_bodyid]
        masks = {name: geom & np.isin(idx,[i for i,g in enumerate(geom_names) if g.startswith(prefix)])
                 for name,prefix in [('book','black_book_1'),('gripper','gripper0'),('arm','robot0_link')]}
        assert all(m.sum()>0 for m in masks.values())
        pixel=np.argwhere(masks['book'])
        y,x=pixel[np.argmin(((pixel-pixel.mean(axis=0))**2).sum(axis=1))]
        world = camera+depth_map[y,x]*(depth+(x-c)/f*right+(y-c)/f*down)
        book = trace.book_id
        book_rot = lambda: trace.data.xmat[book].reshape(3,3)
        surface_local = book_rot().T@(world-trace.data.xpos[book])
        def uv(q):
            d=q-camera
            return [((f*(d@right)/(d@depth)+c)+.5)*W/S-.5,
                    ((f*(d@down)/(d@depth)+c)+.5)*H/S-.5]
        raw=demo.images['agentview_rgb'][0][::-1]
        Image.fromarray(raw).save(INFO/'agentview_upright_128.png')
        Image.fromarray(raw).resize((W,H),Image.Resampling.BICUBIC).save(OUT/(P+'.png'))
        np.save(OUT/(P+'_obj_mask.npy'),mask_resize(masks['book']))
        np.save(INFO/'panda_gripper_mask.npy',mask_resize(masks['gripper']))
        np.save(INFO/'panda_arm_and_gripper_mask.npy',mask_resize(masks['arm']|masks['gripper']))
        with open(OUT/(P+'.txt'),'w') as out: out.write('Pick up the black book and place it in the back compartment of the desk caddy.\n')
        (OUT/(P+'_seed.txt')).write_text('173\n')
        all_obj,all_pads,dist=[],[],[]
        def record():
            material=trace.data.xpos[book]+book_rot()@surface_local
            middle=np.mean([trace.data.geom_xpos[g] for g in trace.pad_side],axis=0)
            all_obj.append(uv(material))
            all_pads.append(uv(middle))
            dist.append(float(np.linalg.norm(middle-trace.data.xpos[book])))
        record()
        for i in range(old['steps']):
            env.step(np.asarray(demo.actions[1+i]))
            record()
        phys_obs=np.rint(np.linspace(0,old['steps'],37)).astype(int)
        start = next(i+1 for i,d in enumerate(contact) if d['any_finger'])
        first_both=next(i+1 for i,d in enumerate(contact) if d['bilateral'])
        first_lift=next(i+1 for i,d in enumerate(contact) if d['lifted_bilateral'])
        lifted=[i+1 for i,d in enumerate(contact) if d['lifted_bilateral']]
        released=next((i+1 for i in range(lifted[-1],len(contact)) if not contact[i]['any_finger']),None)
        end=old['steps'] if released is None else released
        keyframes=np.array([int(np.abs(phys_obs-i).argmin()) for i in (start,end)])
        arm_track=np.asarray(all_pads)[phys_obs].astype('float32')
        book_track=np.asarray(all_obj)[phys_obs].astype('float32')
        assert np.all((arm_track>0)&(arm_track<np.array([W,H]))) and np.all((book_track>0)&(book_track<np.array([W,H])))
        np.save(OUT/(P+'_robot.npy'),arm_track)
        np.save(OUT/(P+'_obj.npy'),book_track)
        np.save(OUT/(P+'_transit.npy'),keyframes)
        open_img=Image.fromarray(raw).resize((W,H),Image.Resampling.BICUBIC)
        from PIL import ImageDraw
        overlay=open_img.convert('RGBA'); layer=Image.new('RGBA',(W,H)); draw=ImageDraw.Draw(layer)
        pix=np.zeros((H,W,4),dtype='uint8')
        pix[mask_resize(masks['book'])]=[247,62,29,120];pix[mask_resize(masks['gripper'])]=[0,230,150,110]
        overlay=Image.alpha_composite(overlay,Image.fromarray(pix));draw=ImageDraw.Draw(overlay)
        for pts,col in [(arm_track,'yellow'),(book_track,'magenta')]:
            xy=[tuple(map(float,pt)) for pt in pts];draw.line(xy,fill=col,width=2);xx,yy=xy[0];draw.ellipse((xx-3,yy-3,xx+3,yy+3),outline=col,width=2)
        overlay.convert('RGB').save(INFO/'condition_overlay.jpg',quality=94)
        onset=next(i for i,d in enumerate(dist) if dist[0]-d>=.01)
        notes=dict(task_id=9,episode=14,rgb_dimensions=[W,H],source_dimensions=[S,S],
            preprocessing='HDF5 obs[0] agentview RGB vertically flipped to upright, bicubic stretch of entire square to 640x480; no crop or border. All XY in 640x480 pixel centers. Masks resized nearest-neighbor.',
            rgb_rerender_mae_u8=float(np.abs(raw.astype(float)-rgb).mean()),mask_pixels_128={k:int(v.sum()) for k,v in masks.items()},
            object_track='Material surface point at visible first-mask pixel closest to its 2D centroid, unprojected by metric axial depth and transported in book local body coordinates.',
            gripper_track='World midpoint of the two finger pad geom centers projected by camera intrinsics and extrinsics.',
            generation_robot_template='Official in-the-wild code takes robot/bridge.pth and bridge_mask.npy; Panda gripper and arm masks are offered only for inspection.',
            root_frames_37=phys_obs.tolist(),reference_20hz_obs=dict(approach_distance_decreased_first_1cm=onset,first_pad_contact=start,first_bilateral=first_both,
            first_lift_2cm_native_bilateral=first_lift,last_airborne_bilateral=lifted[-1],first_contact_free_after_carry=released,interaction_condition_end=end),
            contact_coordinates='Control i is observed as obs[i+1]. Start is first pad touch, end is first no-pad-contact after carrying or the expert success endpoint when release is censored. 37 targets uniformly span the expert recording until task success.',
            nearest_condition_frames=[int(np.abs(phys_obs-i).argmin()) for i in (onset,start,first_lift)],transit=keyframes.tolist(),
            nominal_control_steps_per_condition_frame=old['steps']/36,book_start_xy=book_track[0].tolist(),gripper_start_xy=arm_track[0].tolist())
        write_json('condition.json',notes,INFO)
        print('INPUT_READY',notes,flush=True)
    finally: env.close()

if __name__=='__main__':run()
