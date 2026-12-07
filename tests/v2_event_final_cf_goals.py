"""Re-evaluate CF object predicates on the exactly reproduced seeded Train scenes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import h5py
import numpy as np

from idm_book_sim import ASSETS, state8
from libero.libero.envs.env_wrapper import ControlEnv
from pilot_wan_robomaster_rebuild import set_physics
from v2_event_final_build import RESYNC, lines


def task(job):
    raw,rows=job
    env=ControlEnv(bddl_file_name=str(ASSETS/'bddl_files/libero_10'/(Path(raw).name.removesuffix('_demo.hdf5')+'.bddl')),
                   use_camera_obs=False,has_offscreen_renderer=False,control_freq=20,ignore_done=True)
    env.seed(173)
    env.reset()
    goals=env.env.parsed_problem['goal_state']
    results=[]
    try:
        for r in rows:
            frames={128}
            for e in r['events']:
                if e['event']=='RELEASE_COMPLETE':
                    frames.update(range(e['t'],min(e['t']+8,128)+1))
            probes,invalid={},[]
            with h5py.File(r['path'],'r') as f:
                for t in sorted(frames):
                    set_physics(env,f['sim_integration_state'][t])
                    env.sim.model.site_rgba[:]=f['site_rgba'][t]
                    q=state8(env.env._get_observations(force_update=True))
                    if not np.allclose(q,f['proprio'][t],atol=1e-7,rtol=0):
                        invalid.append(t)
                        continue
                    result=[bool(env.env._eval_predicate(g)) for g in goals]
                    assert bool(env.check_success())==all(result)
                    probes[t]=result
            # CF has a fixed 128-action collection budget. A satisfied native predicate is recorded
            # separately; there is no logged success termination at the boundary.
            results.append(dict(task=r['task'],episode=r['episode'],row=r['row'],goals=goals,source='cf',
                                release_probe_states=probes,native_at_end=probes.get(128),
                                terminal_verified_success=None,rejected_probe_frames=invalid))
    finally:
        env.close()
    return results


def main(out):
    groups=defaultdict(list)
    experts={r['task']:r['raw'] for r in lines(RESYNC/'expert_sources.jsonl')}
    for r in lines(out/'episodes.jsonl'):
        if r['source']=='cf':
            groups[r['task']].append(r)
    assert sum(map(len,groups.values()))==3399
    tmp=out/'cf_native_seeded.jsonl.tmp'
    with tmp.open('w') as f,ProcessPoolExecutor(max_workers=10) as pool:
        for group in pool.map(task,[(experts[t],rows) for t,rows in sorted(groups.items())]):
            print('task',group[0]['task'],len(group),flush=True)
            for r in group:
                print(json.dumps(r),file=f)
    tmp.rename(out/'cf_native_seeded.jsonl')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
