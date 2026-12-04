"""Lock the LIBERO-10 Val panel and verify expert simulator starts."""

import argparse
from pathlib import Path

import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv

from diagnose_b1_place import initialize, read
from idm_book_data import Demo, ROOT, write_json
from idm_book_sim import ASSETS, state8
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks, VAL_BOOK


SPLIT = ROOT / "experiments/idm-asymmetric-r1/split.json"
STAGE2 = ROOT / "experiments/b1-stage2-7woDs2Ez"
BOOK_600 = ROOT / "experiments/stage2-slot-val-jSZ9ypS8/fixed"


def make_env(case, *, cameras=True):
    kwargs = dict(bddl_file_name=case["bddl"], control_freq=20, ignore_done=True,
                  camera_heights=128, camera_widths=128)
    env = (OffScreenRenderEnv(**kwargs) if cameras else
           ControlEnv(**kwargs,use_camera_obs=False,has_offscreen_renderer=False))
    env.seed(173)
    env.reset()
    return env


def lock(root):
    data = Tracks()
    verify_split(data)
    all_cases = []
    try:
        for task,path in sorted(data.paths.items()):
            eligible = sorted(e for k,e in data.splits["val"]["experts"] if k==task)
            chosen = VAL_BOOK if task==9 else sorted(np.random.default_rng([173,task]).choice(
                eligible,size=3,replace=False).tolist())
            assert all([task,ep] in data.splits["val"]["experts"] for ep in chosen)
            stem = path.name.removesuffix("_demo.hdf5")
            bddl = ASSETS/"bddl_files/libero_10"/(stem+".bddl")
            assert bddl.is_file()
            for ep in chosen:
                controls = data.expert_length(task,ep)-1
                all_cases.append(dict(task=task,demo=ep,name=stem,hdf5=str(path),bddl=str(bddl),
                                      expert_controls=controls,deadline=controls+160))
    finally:
        data.close()
    assert len({(c["task"],c["demo"]) for c in all_cases})==30
    write_json("panel_manifest.json",dict(split=str(SPLIT),sampling_seed=173,
               sampling="uniform without replacement within task, sorted; book panel reused",
               validation_only=True,cases=all_cases),root)
    return all_cases


def expert_check(root):
    cases = read(root/"panel_manifest.json")["cases"]
    expert = []
    for case in cases:
        demo = Demo(case["demo"],raw=case["hdf5"],load_images=False)
        env = make_env(case,cameras=False)
        try:
            obs = initialize(env,demo)
            init_error = np.max(np.abs(state8(obs)-demo.proprio[0]))
            assert init_error < 2e-3, (case,init_error)
            goals = env.env.parsed_problem["goal_state"]
            solved = None
            first_goals = [None]*len(goals)
            for t,a in enumerate(demo.actions[1:],1):
                env.step(a)
                for i,g in enumerate(goals):
                    if first_goals[i] is None and env.env._eval_predicate(g):
                        first_goals[i]=t
                if env.check_success():
                    solved=t
                    break
            # Recorded outcomes are the reference. Open-loop replay can drift
            # after an early contact even with a verified observation-0 reset.
            recorded_success = None
            for t in range(1,min(demo.length,len(demo.states)-1)):
                env.set_state(demo.states[t+1])
                env.sim.forward()
                if env.check_success():
                    recorded_success=t
                    break
            assert solved is not None or recorded_success is not None,(case,goals,first_goals)
            expert.append(dict(task=case["task"],demo=case["demo"],goals=goals,
                               first_predicates=first_goals,replay_first_success=solved,
                               recorded_first_success=recorded_success,
                               max_reset_state8_error=float(init_error)))
        finally:
            env.close()
    write_json("expert_replay.json",expert,root)
    print("LOCKED_VAL_AND_EXPERT_REPLAY_OK",len(expert),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    if not (args.root/"panel_manifest.json").exists():
        lock(args.root)
    expert_check(args.root)
