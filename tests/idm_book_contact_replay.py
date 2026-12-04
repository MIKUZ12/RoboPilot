"""Read contacts at each MuJoCo tick while replaying the already executed closed-loop controls."""

import argparse
import json
from unittest.mock import patch

import numpy as np

from idm_book_data import Demo, OUT, write_json
from idm_book_sim import ContactTrace, make_env, start_demo, state8


def replay(demo, arm, directory=OUT):
    source = json.loads((directory / f"sim_{demo.number}_{arm}.json").read_text())
    env = make_env()
    try:
        start_demo(env, demo)
        env.step(demo.actions[0])
        obs = env.set_init_state(demo.states[1])
        trace = ContactTrace(env)
        original_step = env.sim.step
        samples = []
        def sample_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            samples.append(trace.measure_contacts())
            return result
        result = []
        max_state = max_width = max_height = 0.
        with patch.object(env.sim, "step", sample_step):
            for chunk in source["chunks"]:
                error = np.abs(state8(obs) - np.asarray(chunk["observed_state"])).max()
                max_state = max(max_state, float(error))
                for action in chunk["actions"]:
                    i = len(result)
                    if i == source["steps"]:
                        break
                    samples.clear()
                    obs, *_ = env.step(np.clip(action, -1., 1.))
                    reference = source["physical_trace"][i]
                    width = float(np.abs(np.diff(obs["robot0_gripper_qpos"]))[0])
                    max_width = max(max_width, abs(width-reference["width_m"]))
                    max_height = max(max_height, abs(samples[-1]["lift_m"]-reference["lift_m"]))
                    peak = max(samples, key=lambda row: row["peak_obstacle_n"])
                    result.append(dict(ticks=len(samples), peak_obstacle_n=peak["peak_obstacle_n"],
                                       peak_pair=peak["peak_pair"],
                                       endpoint_finger_contacts=samples[-1]["finger_contacts"],
                                       any_finger=any(bool(x["finger_contacts"]) for x in samples),
                                       bilateral=any(len(x["finger_contacts"]) == 2 for x in samples),
                                       lifted_bilateral=any(len(x["finger_contacts"]) == 2 and
                                           x["lift_m"] >= .02 and not x["table_contact"] for x in samples)))
        if len(result) != source["steps"] or max(max_state, max_width, max_height) > 1e-5:
            raise RuntimeError(f"Action replay differs from live rollouts: {max_state=} {max_width=} {max_height=}")
        span = []
        grasped = False
        for ref, sub in zip(source["physical_trace"], result):
            if ref["lift_m"] >= .02 and not ref["table_contact"]:
                span.append(sub["lifted_bilateral"])
                if len(span) >= 3 and any(span):
                    grasped = True
            else:
                span = []
        peak = max(result, key=lambda row: row["peak_obstacle_n"])
        data = dict(demo=demo.number, arm=arm, max_state_difference=max_state,
                    max_width_difference_m=max_width, max_height_difference_m=max_height,
                    fingerpad_geoms={trace.geom_names[g]: side for g, side in trace.pad_side.items()},
                    native_dt=float(env.env.model_timestep), total_native_ticks=sum(r["ticks"] for r in result),
                    first_bilateral=next((i for i, r in enumerate(result) if r["bilateral"]), None),
                    grasped=grasped, collision=peak["peak_obstacle_n"] >= 5, peak_pair=peak["peak_pair"],
                    peak_obstacle_n=peak["peak_obstacle_n"], collision_ticks=sum(r["peak_obstacle_n"] >= 5 for r in result),
                    per_control=result)
        write_json(f"contact_{demo.number}_{arm}.json", data, directory)
        # Control steps and reference observations stay intact. Refresh only the
        # derived endpoint contact labels from the state-matched instrumented replay.
        for row, contact in zip(source["physical_trace"], result):
            row["finger_contacts"] = contact["endpoint_finger_contacts"]
        trace.rows = source["physical_trace"]
        source["summary"] = trace.summary(float(abs(source["initial_state"][-2] - source["initial_state"][-1])))
        source["native_contact_file"] = f"contact_{demo.number}_{arm}.json"
        write_json(f"sim_{demo.number}_{arm}.json", source, directory)
        print("CONTACT", demo.number, arm, {k:v for k,v in data.items() if k!="per_control"}, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["expert", "A", "B1", "B2"])
    parser.add_argument("--demos", type=int, nargs="+", default=[0,1,2,3])
    args = parser.parse_args()
    for n in args.demos:
        demo = Demo(n)
        for a in args.arms:
            target = OUT / f"contact_{n}_{a}.json"
            if not target.exists() or "fingerpad_geoms" not in json.loads(target.read_text()):
                replay(demo, a)
