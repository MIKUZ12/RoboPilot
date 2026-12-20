"""Native RoboTwin 2.0. The expert is used exclusively to freeze feasible seeds."""
from rt37_jitter_eval.common import *
import sys,os,copy,json,time,random,traceback
import numpy as np
from PIL import Image
import yaml

def bootstrap():
    from eval_policy_wrapper import bootstrap_robotwin_module
    base=T/'RoboTwin'
    wd=Path(os.environ['ROBOTWIN_RUNTIME_ROOT']).resolve()
    (wd/'eval_result').mkdir(exist_ok=True,parents=True)
    assets=wd/'assets'
    assets.mkdir(exist_ok=True)
    for f in (base/'assets').iterdir():
        target=assets/f.name
        if f.name=='objects' and (X/'assets/verified.json').exists():
            f=X/'assets/objects'
        if not target.exists():target.symlink_to(f,target_is_directory=f.is_dir())
    if not (assets/'background_texture').is_symlink():
        (assets/'background_texture').symlink_to(Path(os.environ['TMPBASE'])/'background_texture',target_is_directory=True)
    module=bootstrap_robotwin_module(install_trace_hooks=False)
    import curobo
    print('cuRobo',curobo.__file__,flush=True)
    assert Path(curobo.__file__).resolve().is_relative_to((X/'runtime/a800/src').resolve())
    from curobo.opt.newton.lbfgs import LBFGSOpt
    import sapien
    def scene(self,config):
        sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(),sapien.render.RenderSystem("cuda:0")])
    sapien.Engine.create_scene=scene
    init=LBFGSOpt.__init__
    def torch_lbfgs(self,config=None):
        init(self,config)
        self.use_cuda_kernel=False
    LBFGSOpt.__init__=torch_lbfgs
    return module

def task_args(task,mod,config):
    a=yaml.safe_load(Path('task_config/'+config+'.yml').read_text())
    y=yaml.safe_load(Path('task_config/_embodiment_config.yml').read_text())
    robot=y[a['embodiment'][0]]['file_path']
    a.update(task_name=task,task_config=config,eval_mode=True,policy_name='RoboPilot37Terra',
             eval_video_log=False,left_robot_file=robot,right_robot_file=robot,dual_arm_embodied=True,
             left_embodiment_config=mod.get_embodiment_config(robot),right_embodiment_config=mod.get_embodiment_config(robot))
    return a

def isolate_table(env):
    # Give every setup the native default bounds of a fresh process.
    # Do not touch table height, bias, assets, distribution, draws or task logic.
    import types,inspect
    original=type(env).get_cluttered_table
    sig=inspect.signature(original)
    expected=([-0.59,0.59],[-0.34,0.34],[0.741])
    assert tuple(sig.parameters[k].default for k in ('xlim','ylim','zlim'))==expected
    def separate(self, *args, **kwargs):
        assert not args and not kwargs
        x,y,z=copy.deepcopy(expected)
        outcome=original(self,xlim=x,ylim=y,zlim=z)
        dx,dy=self.table_xy_bias
        assert np.allclose(x,np.add(expected[0],dx)) and np.allclose(y,np.add(expected[1],dy))
        self._rp_bounds=dict(x=x,y=y,z=z,bias=[dx,dy])
        return outcome
    env.get_cluttered_table=types.MethodType(separate,env)
    env._rp_bounds=None

def setup(env,a,seed,index):
    isolate_table(env)
    random.seed(seed)
    env.setup_demo(now_ep_num=index, seed=seed, is_test=True,**copy.deepcopy(a))

def physical(env):
    # Verification only, never sent to the policy.
    actors=[]
    for actor in env.scene.get_all_actors():
        p=actor.get_pose()
        actors.append([str(actor.get_name()),np.r_[p.p,p.q].tolist()])
    return dict(actors=actors,joints=env.robot.left_entity.get_qpos().tolist())

def difference(prev,cur):
    if [a[0] for a in prev['actors']]!=[a[0] for a in cur['actors']]:return 1e3
    d=max(abs(np.array(prev['joints'])-cur['joints']))
    for (_,p),(_,q) in zip(prev['actors'],cur['actors']):
        p,q=np.array(p),np.array(q)
        d=max(d,max(abs(p[:3]-q[:3])),min(max(abs(p[3:]-q[3:])),max(abs(p[3:]+q[3:]))))
    return float(d)

def public(obs):
    c=obs['observation']
    result=dict(images=[np.asarray(c[k]['rgb'],dtype=np.uint8).copy() for k in CAMS],
                K=np.asarray(c[CAMS[0]]['intrinsic_cv']),E=np.asarray(c[CAMS[0]]['extrinsic_cv']),
                state=np.concatenate([np.r_[obs['endpose'][a+'_endpose'],obs['endpose'][a+'_gripper']] for a in ARMS]))
    assert all(x.shape==(240,320,3) for x in result['images']) and result['images'][0].std()>2
    assert result['state'].shape==(16,) and np.isfinite(result['state']).all()
    return result

def pick_instructions(mod,task,info):
    pool=mod.generate_episode_descriptions(task,[info],100)
    assert pool[0]['unseen']
    text=str(np.random.choice(pool[0]['unseen']))
    assert text.strip() and '{' not in text
    return text
