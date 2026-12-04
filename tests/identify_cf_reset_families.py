"""Recover shared LIBERO reset families from unmoved randomized scene objects."""

import json

import numpy as np
import torch
from libero.libero.envs.env_wrapper import ControlEnv

from idm_book_sim import ASSETS
from replay_cf_source_episodes import context_states
from trace_cf_parents import DATA, OUT


def main():
    tasks = json.loads((DATA/"dataset.json").read_text())["tasks"]
    metadata = json.loads((OUT/"cf_parent_provenance.json").read_text())["parents"]
    targets = context_states()
    result = {}
    for item in tasks:
        t = item["task_id"]
        bddl, = (ASSETS/"bddl_files/libero_10").glob("*_"+item["prompt"].replace(" ","_")+".bddl")
        initials = np.asarray(torch.load(ASSETS/"init_files/libero_10"/(bddl.stem+".pruned_init"),
                                         weights_only=False, map_location="cpu"))
        env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                         has_offscreen_renderer=False, control_freq=20, hard_reset=False, ignore_done=True)
        try:
            model = env.sim.model
            indices = model.jnt_qposadr[model.jnt_type == 0].astype(int) + 1
        finally:
            env.close()
        for k,row in metadata.items():
            if row["task"] != t:
                continue
            matches = {}
            ambiguous = {}
            for cid,state in targets[int(k)]:
                candidates = set()
                nearby = set()
                for j in indices:
                    dist = np.linalg.norm(initials[:,j:j+2]-state[j:j+2],axis=1)
                    order = np.argsort(dist)
                    # A stationary object's XY should be within 0.1 mm of the
                    # bank and the nearest alternative should be at least 1 mm away.
                    if dist[order[0]] < .0001 and dist[order[1]] > .001:
                        candidates.add(int(order[0]))
                    elif dist[order[0]] < .0001:
                        nearby.update(np.flatnonzero(dist <= .001).tolist())
                for index in candidates:
                    matches.setdefault(index,[]).append(cid)
                for index in nearby:
                    ambiguous.setdefault(index,[]).append(cid)
            # If every stationary landmark is ambiguous, co-assign ALL nearby
            # reset IDs to one partition. Do not break a tie by nearest distance.
            result[k] = dict(task=t, context_count=len(targets[int(k)]),
                             possible_resets=matches or ambiguous, unique_landmark=bool(matches))
    (OUT/"cf_reset_families.json").write_text(json.dumps(result,indent=2)+"\n")
    for t in range(len(tasks)):
        rows=[(k,{i:len(ids) for i,ids in v["possible_resets"].items()}) for k,v in result.items() if v["task"]==t]
        print(t,"no votes", [k for k,cs in rows if not cs],"multiple",[(k,cs) for k,cs in rows if len(cs)>1])
    print("Book test reset support",[(k,{i:len(ids) for i,ids in result[str(k)]["possible_resets"].items()})
                                     for k in (202,229,57,205)])


if __name__ == "__main__":
    main()
