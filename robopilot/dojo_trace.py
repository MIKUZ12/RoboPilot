"""Read-only diagnostics of the task scorer in an independent reproduction."""
import os,json
from pathlib import Path
import numpy as np
from env.reward_manager.reward_manager import RewardManager
from env.reward_manager.func_parser import cal_quat_dis
step=RewardManager.step
def trace(self,*args,**kw):
    left=len(self.check_list[0])
    result=step(self,*args,**kw)
    fp=self.func_parser
    info=dict(remaining=len(self.check_list[0]),prior=left,query_hits=[x[2] for x in self.query_list[0]])
    if os.getenv("RP_TASK")=="imitate_sorting_sequence":
        for arm in ('left_arm','right_arm','support_arm0'):
            robot=fp.robot_manager.get_robot_by_arm_name(arm)
            pose=fp.robot_manager.get_real_endpose(robot)[0]
            origin=fp.robot_origin_endpose[0][robot.arm_name]
            info[arm]=[float(np.abs(np.array(pose[:3])-np.array(origin[:3])).max()),float(cal_quat_dis(pose[3:],origin[3:])*180/np.pi)]
    elif os.getenv("RP_TASK")=="cover_blocks":
        cups=['cup0','cup1','cup2']
        for label in ('red','green','blue'):
            info[label]=bool(fp.is_A_covered_by_any_of_B(dict(label_A=label,label_B_list=cups,inverted_cup=True,env_idx=0)))
        for cup in cups:
            info[cup]=[float(x) for x in fp.get_label_pose(cup)[0][0][:3]]
    with (Path(os.environ['H20_OUT'])/'scoring.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
    return result
RewardManager.step=trace
