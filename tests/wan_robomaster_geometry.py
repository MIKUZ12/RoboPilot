"""LIBERO renderer and instance geometry for synchronized Train samples."""

import os

from libero.libero.envs.env_wrapper import ControlEnv
import mujoco
import numpy as np
from robosuite.utils.camera_utils import get_camera_segmentation

from idm_book_sim import ASSETS
from libero10_val_trace import ValContact
from probe_wan_robomaster_replay import camera


def scene(path):
    bddl=ASSETS/'bddl_files/libero_10'/(path.name.removesuffix('_demo.hdf5')+'.bddl')
    env=ControlEnv(bddl_file_name=str(bddl),use_camera_obs=False,has_offscreen_renderer=True,
                   camera_heights=128,camera_widths=128,control_freq=20,ignore_done=True)
    env.seed(173)
    env.reset()
    return env


class Geometry:
    def __init__(self, env):
        self.env=env
        self.trace=ValContact(env)
        self.calibration=camera(env)
        self.names=tuple(self.trace.targets)
        model=env.sim.model
        body_names=[model.body_id2name(int(b)) or '' for b in model.geom_bodyid]
        groups=[]
        for name in self.names:
            roots={int(model.geom_bodyid[g]) for g in self.trace.targets[name]['geoms']}
            groups.append([i for i,b in enumerate(model.geom_bodyid) if self.trace._under(int(b),roots)])
        self.visible=[[i for i,b in enumerate(body_names) if b.startswith(('robot0_link','gripper0'))],*groups]

    def read(self):
        sim=self.env.sim
        data=self.trace.data
        arm=sim.data.geom_xpos[list(self.trace.pads)].mean(axis=0)
        objects=np.asarray([self.trace._pose(name)[0] for name in self.names])
        touched=np.zeros(len(self.names),dtype=bool)
        sides=[set() for _ in self.names]
        for c in data.contact[:data.ncon]:
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if self.trace.robot.get(a)!='hand':
                    continue
                for name in self.trace.geom_targets[b]:
                    i=self.names.index(name)
                    touched[i]=True
                    if a in self.trace.pads:
                        sides[i].add(self.trace.pads[a])
        held=np.array([len(contacts)==2 for contacts in sides])
        segmentation=get_camera_segmentation(sim,'agentview',128,128)
        geom=segmentation[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM)
        masks=np.asarray([geom & np.isin(segmentation[...,1],ids) for ids in self.visible])
        return arm,objects,np.packbits(masks,axis=-1),touched,held


def store(path,**data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp.npz')
    try:
        np.savez(tmp,**data)
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
