"""Compare each robot-only FK finger to its named MuJoCo finger on allowed Train anchors."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from idm_book_sim import local_model
from pilot_wan_robomaster_rebuild import set_physics
from wan_robomaster_geometry import scene
from wan_v2_train_geometry import INDEX, pad_positions, project, xml_camera


def check(out):
    rows = json.loads(INDEX.read_text())['records']
    evidence = []
    for task in (0, 4, 8):
        expert = next(r for r in rows if r['task'] == task and r['source'] == 'expert')
        cf = next(r for r in rows if r['task'] == task and r['source'] == 'cf')
        env = scene(Path(expert['raw']))
        try:
            for r in (cf, expert):
                with h5py.File(r['path']) as stored, h5py.File(expert['raw']) as raw:
                    if r['source'] == 'cf':
                        provenance = json.loads(stored.attrs['provenance'])
                        xml = Path(provenance['xml']).read_text()
                        frames = np.arange(len(stored['proprio']))
                    else:
                        demo = raw[f"data/demo_{r['episode']}"]
                        xml = demo.attrs['model_file']
                        frames = np.flatnonzero(stored['frame_ok'][:])
                    env.reset_from_xml_string(local_model(xml))
                    env.sim.reset()
                    fingers = env.robots[0].gripper.important_geoms
                    ids = [env.sim.model.geom_name2id(fingers[f'{side}_fingerpad'][0]) for side in ('left','right')]
                    indices = frames[np.unique(np.linspace(0,len(frames)-1,17,dtype=int))]
                    errors = []
                    for t in indices:
                        if r['source'] == 'cf':
                            set_physics(env, stored['sim_integration_state'][t])
                            camera = (stored['camera_position'][t,0], stored['camera_rotation'][t,0], stored['camera_fovy'][0])
                        else:
                            env.sim.set_state_from_flattened(demo['states'][t+1])
                            env.sim.forward()
                            camera = xml_camera(xml)
                        pred = project(pad_positions(stored['proprio'][t]), *camera)[0]
                        truth = project(env.sim.data.geom_xpos[ids], *camera)[0]
                        errors.append(np.linalg.norm(pred-truth,axis=1))
                    evidence.append(dict(task=task, source=r['source'], episode=r['episode'], frames=indices.tolist(),
                                         finger_names=[env.sim.model.geom_id2name(i) for i in ids],
                                         max_left_right_px=np.max(errors,axis=0).tolist()))
        finally:
            env.close()
    (out/'fk_named_fingers.json').write_text(json.dumps(evidence,indent=2))
    assert max(max(a['max_left_right_px']) for a in evidence) < 1
    print([(r['source'],r['task'],r['max_left_right_px']) for r in evidence])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    check(p.parse_args().out)
