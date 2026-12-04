"""Contact and predicate diagnostics shared by the LIBERO-10 Val rollouts."""

from collections import defaultdict
from unittest.mock import patch

import mujoco
import numpy as np


COLLISION_N = 5.0
APPROACH_M = .08
LIFT_M = .02
FAILURES = {
    1: "未接近目标",
    2: "未抓起或未触发交互",
    3: "抓起后搬运偏移或碰撞",
    4: "到达目标区但未触发成功谓词",
}


class ValContact:
    def __init__(self, env, *, book=False):
        self.env = env
        self.domain = env.env
        model = env.sim.model
        self.model = model._model
        self.data = env.sim.data._data
        self.physics = env.sim.step
        self.book = book
        self.names = [(model.body_id2name(int(b)) or "",model.geom_id2name(i) or "")
                      for i,b in enumerate(self.model.geom_bodyid)]
        self.robot = {i: "hand" if "gripper0" in body else "arm"
                      for i,(body,_) in enumerate(self.names)
                      if "gripper0" in body or ("robot0_link" in body and "robot0_link0" not in body)}
        finger = env.robots[0].gripper.important_geoms
        self.pads = {model.geom_name2id(name):side for side in ("left","right")
                     for name in finger[side+"_fingerpad"]}
        self.goals = [tuple(g) for g in self.domain.parsed_problem["goal_state"]]
        self.targets = {}
        self.geom_targets = defaultdict(list)
        self.initial = {}
        for goal in self.goals:
            predicate, name, *_ = goal
            if name in self.targets:
                continue
            active = self.domain.object_states_dict[name]
            site = self.domain.object_sites_dict.get(name)
            source = self.domain.get_object(name if site is None else active.parent_name)
            geoms = [model.geom_name2id(g) for g in source.contact_geoms]
            joints = [] if predicate in ("in","on") else [
                model.joint_name2id(j) for j in (source.joints if site is None else (site.joints or []))]
            if joints:
                moving = set(self.model.jnt_bodyid[joints].tolist())
                specific = [g for g in geoms if self._under(int(self.model.geom_bodyid[g]),moving)]
                geoms = specific or geoms
            assert geoms,(goal,source)
            self.targets[name] = dict(geoms=geoms,joints=joints,active=active)
            for g in geoms:
                self.geom_targets[g].append(name)
            self.initial[name] = self._pose(name)
        self.initial_goals = [bool(self.domain._eval_predicate(g)) for g in self.goals]
        self.rows = []
        self.force = np.empty(6)

    def _under(self, body, roots):
        while body:
            if body in roots:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def _pose(self, name):
        target = self.targets[name]
        pos = np.asarray(target["active"].get_geom_state()["pos"]).copy()
        q = self.data.qpos[self.model.jnt_qposadr[target["joints"]]].tolist()
        return pos,q

    def _fixture_near(self, name, goal):
        pos, _ = self._pose(name)
        dst = goal[2]
        target = self.domain.object_states_dict[dst]
        xy = pos[:2] - np.asarray(target.get_geom_state()["pos"])[:2]
        site = self.domain.object_sites_dict.get(dst)
        if site is None:
            return bool(np.linalg.norm(xy)<.03),float(np.linalg.norm(xy))
        rotation = self.env.sim.data.get_site_xmat(dst)
        half = np.abs(rotation@site.size)
        return bool((np.abs(xy)<half[:2]).all()),float(np.linalg.norm(xy))

    def _sample(self, *args, **kwargs):
        result = self.physics(*args,**kwargs)
        self.ticks += 1
        pads = defaultdict(set)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            for a,b in ((contact.geom1,contact.geom2),(contact.geom2,contact.geom1)):
                if a not in self.robot or b in self.robot or "robot0" in self.names[b][0]:
                    continue
                targets = self.geom_targets[b]
                if self.robot[a]=="hand":
                    self.touched.update(targets)
                    if a in self.pads:
                        for name in targets:
                            pads[name].add(self.pads[a])
                if self.book:
                    obstacle = any(s in "/".join(self.names[b]) for s in ("table","desk_caddy","mug","floor"))
                else:
                    # The arm contacting a task object is an obstacle contact.
                    # Hand contact on the manipuland or moving goal fixture is intended.
                    obstacle = self.robot[a]=="arm" or not targets
                if obstacle:
                    mujoco.mj_contactForce(self.model,self.data,i,self.force)
                    if self.force[0]>self.peak:
                        self.peak = float(self.force[0])
                        self.pair = ["/".join(self.names[a]),"/".join(self.names[b])]
        for name,sides in pads.items():
            if len(sides)==2:
                self.bilateral.add(name)
                pos,_ = self._pose(name)
                if pos[2]-self.initial[name][0][2]>=LIFT_M:
                    self.lifted.add(name)
        return result

    def execute(self, action):
        self.peak,self.ticks,self.pair = 0.,0,None
        self.touched,self.bilateral,self.lifted = set(),set(),set()
        with patch.object(self.env.sim,"step",self._sample):
            obs,_,done,_ = self.env.step(action)
        assert self.ticks==25
        finger_mid = np.mean([self.data.geom_xpos[g] for g in self.pads],axis=0)
        target_status = {}
        for name,row in self.targets.items():
            pos,q = self._pose(name)
            p0,q0 = self.initial[name]
            target_status[name] = dict(touch=name in self.touched,bilateral=name in self.bilateral,
                lift=name in self.lifted,z=float(pos[2]-p0[2]),move=float(np.linalg.norm(pos-p0)),
                joint_move=max((abs(a-b) for a,b in zip(q,q0,strict=True)),default=0.),
                near_hand=float(np.linalg.norm(self.data.geom_xpos[row["geoms"]]-finger_mid,axis=1).min()))
        near = [self._fixture_near(g[1],g) if g[0] in ("in","on") else (None,None) for g in self.goals]
        predicates = [bool(self.domain._eval_predicate(g)) for g in self.goals]
        success = bool(self.env.check_success())
        assert success==all(predicates)
        self.rows.append(dict(t=len(self.rows)+1,success=success,goals=predicates,targets=target_status,
                              near_goal=[v[0] for v in near], goal_xy_m=[v[1] for v in near],
                              peak_n=self.peak,peak_pair=self.pair,action=action.tolist()))
        return obs,done or success

    def summarize(self):
        end=self.rows[-1]
        peaks=max(self.rows,key=lambda r:r["peak_n"])
        hit=next((r for r in self.rows if r["peak_n"]>=COLLISION_N),None)
        goals=[]
        for i,g in enumerate(self.goals):
            name=g[1]
            rows=[r["targets"][name] for r in self.rows]
            touch, lift = any(r["touch"] for r in rows), any(r["lift"] for r in rows)
            approached = min(r["near_hand"] for r in rows)<APPROACH_M or touch
            near = any(r["near_goal"][i] for r in self.rows)
            movement = max(r["move"] for r in rows)
            joint_move = max(r["joint_move"] for r in rows)
            prior_ok = any(r["goals"][i] for r in self.rows)
            moved = (lift or (touch and movement>=LIFT_M)) if g[0] in ("in","on") else joint_move>=.02
            category = None
            select = len(self.rows)
            if not end["goals"][i]:
                if prior_ok or (moved and near):
                    category = 4
                    finite=[r for r in self.rows if r["near_goal"][i]]
                    select = min(finite,key=lambda r:r["goal_xy_m"][i])["t"] if finite else select
                elif moved:
                    category = 3 if g[0] in ("in","on") else 4
                    select = hit["t"] if category==3 and hit is not None else select
                else:
                    category = 2 if approached else 1
                    select = min(self.rows,key=lambda r:r["targets"][name]["near_hand"])["t"]
            goals.append(dict(goal=g,initial=self.initial_goals[i],final=end["goals"][i],
                              ever=prior_ok,touched=touch,lifted_bilateral=lift,approached=approached,
                              nearest_hand_cm=100*min(r["near_hand"] for r in rows),
                              xy_reached=near,max_move_cm=100*movement,max_joint_move=joint_move,
                              category=category,representative_t=select))
        failed=[g for g in goals if g["category"] is not None]
        primary=min(failed,key=lambda g:g["category"]) if failed else None
        return dict(success=end["success"],steps=len(self.rows),collision=hit is not None,
                    first_collision_step=hit["t"] if hit else None,peak_force_n=peaks["peak_n"],
                    peak_collision_pair=peaks["peak_pair"],goals=goals,
                    touched=any(g["touched"] for g in goals),lifted=any(g["lifted_bilateral"] for g in goals),
                    failure=primary["category"] if primary else None,
                    representative_t=primary["representative_t"] if primary else len(self.rows))
