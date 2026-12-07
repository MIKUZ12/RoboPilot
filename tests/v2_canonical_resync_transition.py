"""Repeat pilot transition probes with independent simulator/controller resets."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv

from idm_book_sim import ASSETS, local_model
from pilot_wan_robomaster_rebuild import synchronize
from v2_canonical_resync import pilots, records, transition_probe


def main(out):
    tests=[]
    for _,r in pilots(records()):
        task,ep=r['task'],r['episode']
        file=Path(r['raw'])
        env=ControlEnv(bddl_file_name=str(ASSETS/'bddl_files/libero_10'/(file.name.removesuffix('_demo.hdf5')+'.bddl')),
                       has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,
                       control_freq=20,ignore_done=True)
        env.seed(173)
        try:
            with h5py.File(file,'r') as raw,h5py.File(out/'pilot/expert'/f'{task}_{ep}.h5','r') as sync:
                d=raw[f'data/demo_{ep}']
                env.reset_from_xml_string(local_model(d.attrs['model_file']))
                env.sim.reset()
                env.sim.set_state_from_flattened(d['states'][0])
                synchronize(env)
                transitions=transition_probe(env,d,sync['simulation_state'][:],sync['actions'][:],
                                             sync['proprio'][:],env.sim.model.site_rgba.copy())
        finally:
            env.close()
        tests.extend(dict(task=task,episode=ep,**t) for t in transitions)
    same=np.array([p['same_index_eef_mm'] for p in tests])
    shifted=np.array([p['minus_one_action_eef_mm'] for p in tests])
    summary=dict(probes=len(tests),same_index_median_mm=float(np.median(same)),same_index_max_mm=float(same.max()),
                 same_index_within_1mm=int((same<=1.).sum()),minus_one_median_mm=float(np.median(shifted)),
                 counterpart='same snapshot and controller reset with previous transition action',
                 held_out_controller_state='unknown, after resetting OSC cache and priming jaw from actions')
    (out/'transition_recheck.json').write_text(json.dumps(summary|{'steps':tests},indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
