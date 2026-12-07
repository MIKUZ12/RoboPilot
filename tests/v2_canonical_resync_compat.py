"""Compare synchronized Expert, historical CF and live Runtime on Train only."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from idm_book_sim import ASSETS, local_model, state8
from open_wam.integrations.libero_rollout import LIBERO_ROLLOUT_VIEW_KEYS, extract_libero_rollout_observation
from pilot_wan_robomaster_rebuild import CAMERAS, physics, set_physics, synchronize
from probe_wan_robomaster_replay import render
from v05_oracle_trajectory_scheduler import PhysicalEvidence
from v2_canonical_resync import VIEWS, capture_state, pilots, records
from wan_robomaster_geometry import Geometry, scene
from wan_v2_runtime import OracleMask
from wan_v2_train_geometry import INDEX


def check_cf(catalog, raw, *, original_reset=False):
    first = {}
    for r in catalog:
        if r['source']=='cf' and r['task'] not in first:
            first[r['task']]=r
    assert len(first)==10
    results=[]
    for task,r in sorted(first.items()):
        env=scene(Path(raw[task]))
        try:
            with h5py.File(r['path'],'r') as f:
                info=json.loads(f.attrs['provenance'])
                if original_reset:
                    # Original build_forks used initialize_cf on a task scene reset from seed 173.
                    # BDDL reset sets mutable fixture body transforms that the XML tree alone may omit.
                    env.seed(173)
                    env.reset()
                else:
                    env.reset_from_xml_string(local_model(Path(info['xml']).read_text()))
                    env.sim.reset()
                base_site=env.sim.model.site_rgba.copy()
                geom=Geometry(env)
                for t in (0,16,64,128):
                    set_physics(env,f['sim_integration_state'][t])
                    env.sim.model.site_rgba[:]=f['site_rgba'][t]
                    obs=env.env._get_observations(force_update=True)
                    pad,obj,mask,touch,held=geom.read()
                    pairs=np.asarray([(c.geom1,c.geom2) for c in env.sim.data.contact[:env.sim.data.ncon]],
                                     dtype=np.int32).reshape(-1,2)
                    b,e=f['contact_offsets'][t:t+2]
                    flags=dict(
                        rgb=[bool(np.array_equal(render(env,c),f[v][t])) for c,v in zip(CAMERAS,VIEWS,strict=True)],
                        proprio=bool(np.allclose(state8(obs),f['proprio'][t],rtol=0,atol=1e-7)),
                        arm=bool(np.allclose(pad,f['arm_xyz'][t],rtol=0,atol=1e-8)),
                        object=bool(np.allclose(obj,f['objects'][t],rtol=0,atol=1e-8)),
                        mask=bool(np.array_equal(mask,f['mask_bits'][t])),
                        touch=bool(np.array_equal(touch,f['touched'][t])),
                        held=bool(np.array_equal(held,f['held'][t])),
                        contact_pairs=bool(np.array_equal(pairs,f['contact_geom_pairs'][b:e])))
                    stored=env.sim.model.site_rgba.copy()
                    env.sim.model.site_rgba[:]=base_site
                    env._post_process()
                    state_derived_matches_stored=bool(np.array_equal(stored,env.sim.model.site_rgba))
                    results.append(dict(task=task, episode=r['episode'], frame=t, checks=flags,
                                        state_derived_sites_equal_archived=state_derived_matches_stored))
        finally:
            env.close()
    return results


def check_runtime(subset):
    from libero.libero.envs.env_wrapper import ControlEnv
    result=[]
    for i,r in pilots(subset):
        if r['task'] not in (0,4,7,9):
            continue
        raw_path=Path(r['raw'])
        env=ControlEnv(bddl_file_name=str(ASSETS/'bddl_files/libero_10'/(raw_path.name.removesuffix('_demo.hdf5')+'.bddl')),
                       camera_names=list(CAMERAS),camera_heights=128,camera_widths=128,
                       use_camera_obs=True,has_offscreen_renderer=True,control_freq=20,ignore_done=True)
        env.seed(173)
        try:
            with h5py.File(raw_path,'r') as raw,h5py.File(r['path'],'r') as old:
                d=raw[f"data/demo_{r['episode']}"]
                env.reset_from_xml_string(local_model(d.attrs['model_file']))
                env.sim.reset()
                env.set_init_state(d['states'][0])
                site=env.sim.model.site_rgba.copy()
                states=d['states']
                a=old['actions'][:]
                q=old['proprio'][:]
                speed=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)
                target=old['names'].asstr()[0]
                start=max(0,min(len(a)-12,int(np.argmax(speed))-6))
                capture_state(env,states[start+1],site)
                env.env.done=False
                env.env.timestep=0
                env.env.cur_time=0
                robot=env.robots[0]
                robot.controller.update(force=True)
                robot.controller.reset_goal()
                robot.gripper.current_action=np.zeros(robot.gripper.dof)
                for _ in range(125):
                    robot.gripper.format_action(np.array([a[max(0,start-1),6]]))
                tracker=PhysicalEvidence(env,book=r['task']==9)
                provider=OracleMask(env.sim)
                snapshots=[]
                for k,action in enumerate(a[start:start+12],1):
                    live,_=tracker.execute(action)
                    if k not in (4,8,12):
                        continue
                    x=extract_libero_rollout_observation(live)
                    live_rgb=np.stack([x[k] for k in LIBERO_ROLLOUT_VIEW_KEYS])
                    live_q=state8(live)
                    live_mask=provider.mask(target)
                    snapshots.append((start+k,physics(env),env.sim.model.site_rgba.copy(),live_rgb,live_q,live_mask))
                # Re-render only after the live prefix is over; forward never enters the execution loop.
                for t,archive,display,live_rgb,live_q,live_mask in snapshots:
                    set_physics(env,archive)
                    env.sim.model.site_rgba[:]=display
                    synchronized=synchronize(env)
                    after=np.stack([render(env,c) for c in CAMERAS])
                    err=np.abs(after.astype(np.int16)-live_rgb.astype(np.int16))
                    result.append(dict(task=r['task'],episode=r['episode'],t=int(t),probe_live_steps=t-start,
                                       rgb_mae=err.mean((1,2,3)).tolist(),
                                       rgb_pixels_gt12=(err.max(-1)>12).mean((1,2)).tolist(),
                                       eef_shift_mm=float(1000*np.linalg.norm(state8(synchronized)[:3]-live_q[:3])),
                                       mask_changed_pixels=int(np.count_nonzero(provider.mask(target)!=live_mask)),
                                       legacy_contact_source='PhysicalEvidence collects within 25 physics substeps'))
        finally:
            env.close()
    return result


def main(out, cf_reload_only, live_recheck_only):
    subset=records()
    raw={r['task']:r['raw'] for _,r in subset}
    catalog=json.loads(INDEX.read_text())['records']
    if cf_reload_only:
        result=json.loads((out/'cf_runtime_sync_audit.json').read_text())
        cf_origin=check_cf(catalog,raw,original_reset=True)
        result['cf_original_seeded_reset_frames']=cf_origin
        result['cf_original_seeded_reset_all_checks']=sum(
            all(v if isinstance(v,bool) else all(v) for v in r['checks'].values()) for r in cf_origin)
        (out/'cf_runtime_sync_audit.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result['cf_original_seeded_reset_all_checks'], '/',len(cf_origin),flush=True)
        return
    if live_recheck_only:
        result=json.loads((out/'cf_runtime_sync_audit.json').read_text())
        live=check_runtime(subset)
        result.setdefault('live_runtime_initial_probe',result['live_runtime_train_steps'])
        result['live_runtime_train_steps']=live
        result['runtime_probe_controller_refresh']='OSC update(force=True) at anchor; continuous live 12-step prefix'
        result['runtime_sample_count']=len(live)
        result['runtime_rgb_not_exact']=sum(any(x>0 for x in r['rgb_mae']) for r in live)
        (out/'cf_runtime_sync_audit.json').write_text(json.dumps(result,indent=2)+'\n')
        return
    cf=check_cf(catalog,raw)
    live=check_runtime(subset)
    result=dict(cf_frozen_snapshot_frames=cf,live_runtime_train_steps=live,patched_runtime=False,
                cf_all_stored_contract_checks=sum(all(v if isinstance(v,bool) else all(v) for v in r['checks'].values()) for r in cf),
                cf_sites_equal=sum(r['state_derived_sites_equal_archived'] for r in cf),
                runtime_sample_count=len(live),runtime_rgb_not_exact=sum(any(x>0 for x in r['rgb_mae']) for r in live))
    (out/'cf_runtime_sync_audit.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--cf-reload-only',action='store_true')
    p.add_argument('--live-recheck-only',action='store_true')
    args=p.parse_args()
    main(args.out,args.cf_reload_only,args.live_recheck_only)
