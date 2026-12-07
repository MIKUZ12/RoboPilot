"""Recompute object-scoped physical evidence from legal Resync snapshots, without stepping."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import mujoco
import numpy as np

from idm_book_sim import local_model
from pilot_wan_robomaster_rebuild import STATE_KIND
from v2_canonical_resync import digest
from v2_event_final_build import RESYNC, dump, lines

V1=RESYNC.parent/'v2-event-phase1-final-IP5AVtGn'


def find_body(model,name):
    for candidate in (name,name+'_main'):
        i=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,candidate)
        if i>=0:
            return i
    site=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,name)
    if site>=0:
        return int(model.site_bodyid[site])
    raise ValueError(f'Unknown native region body: {name}')


def body_geoms(model,body):
    descendants={body}
    for i,b in enumerate(model.body_parentid):
        if i!=0 and b in descendants:
            descendants.add(i)
    return set(np.flatnonzero(np.isin(model.geom_bodyid,list(descendants))))


def record_contacts(model,data,contacts,names,robot,force):
    supported=defaultdict(list)
    for i,c in enumerate(contacts):
        if c.efc_address<0:
            continue
        a,b=int(c.geom1),int(c.geom2)
        if a in robot or b in robot:
            continue
        mujoco.mj_contactForce(model,data,i,force)
        if force[0]<=1e-6:
            continue
        # MuJoCo reports force in the contact frame on geom2. A side contact
        # can carry vertical load by friction even if its normal is horizontal.
        upward=float(c.frame.reshape(3,3)[:,2]@force[:3])
        if abs(upward)<=1e-6:
            continue
        obj,other=(b,a) if upward>0 else (a,b)
        supported[obj].append((other,names[int(model.geom_bodyid[other])],abs(upward)))
    return supported


def probe_task(job):
    items,native=job
    result=[]
    with h5py.File(items[0][0]['raw'],'r') as source:
        for r, objects in items:
            assert digest(r['path'])==r['sha256']
            logged=native[r['row']]
            demo=source[f"data/demo_{r['episode']}"]
            from hashlib import sha256
            xml=demo.attrs['model_file']
            assert sha256(xml.encode()).hexdigest()==r['raw_xml_sha256']
            model=mujoco.MjModel.from_xml_string(local_model(xml))
            data=mujoco.MjData(model)
            goals=logged['goals']
            body_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or '<world>' for i in range(model.nbody)]
            robot={i for i,b in enumerate(model.geom_bodyid) if body_names[b].startswith(('gripper0','robot0'))}
            pad_ids=[model.geom(f'gripper0_finger{j}_pad_collision').id for j in (1,2)]
            details=defaultdict(dict)
            force=np.zeros(6)
            with h5py.File(r['path'],'r') as f:
                names=list(f['names'].asstr()[:])
                a=f['actions'][:]
                assert np.array_equal(a,demo['actions'][1:r['frames']])
                poses=f['objects'][:];pads=f['arm_xyz'][:];qpos=f['proprio'][:]
                goal_obs=f['goal_predicates'][:]
                assert np.array_equal(goal_obs[-1],logged['native_at_end'])
                held=f['held'][:]; touched=f['touched'][:]
                offsets=f['contact_offsets'][:];stored=f['contact_geom_pairs'][:]
                states=f['sim_integration_state'][:];sites=f['site_rgba'][:]
                maps={}
                for name in objects:
                    body=find_body(model,name)
                    gids=[i for i,q in enumerate(goals) if len(q)>=2 and q[1]==name]
                    dest=defaultdict(list)
                    for i in gids:
                        goal=goals[i]
                        if goal[0] not in ('on','in') or len(goal)<3:
                            continue
                        for k in body_geoms(model,find_body(model,goal[2])):
                            dest[k].append(i)
                    geoms=body_geoms(model,body)
                    weight=float(model.body_subtreemass[body]*np.linalg.norm(model.opt.gravity))
                    maps[name]=(names.index(name),body,geoms,gids,dest,weight)
                for t in sorted(set().union(*objects.values())):
                    model.site_rgba[:]=sites[t]
                    mujoco.mj_setState(model,data,states[t],STATE_KIND)
                    mujoco.mj_forward(model,data)
                    contacts=data.contact[:data.ncon]
                    pairs=np.asarray([(int(c.geom1),int(c.geom2)) for c in contacts],dtype=np.int32).reshape(-1,2)
                    assert np.array_equal(pairs,stored[offsets[t]:offsets[t+1]]),(r['row'],t)
                    assert np.allclose(data.geom_xpos[pad_ids].mean(0),pads[t],atol=1e-8,rtol=0)
                    pred=goal_obs[t]
                    support_map=record_contacts(model,data,contacts,body_names,robot,force)
                    for name,idx in objects.items():
                        if t not in idx:continue
                        j,body,geoms,gids,dest,weight=maps[name]
                        force_rows=[(name_,load,dest.get(other,[])) for geom in geoms
                                 for other,name_,load in support_map[geom]]
                        aggregate=defaultdict(float)
                        for parent,load,indices in force_rows:
                            aggregate[parent,tuple(indices)]+=load
                        support=[(parent,load,list(indices)) for (parent,indices),load in sorted(aggregate.items())
                                 if load>=.1*weight]
                        goal_support=any(indices and all(pred[x] for x in indices) for _,_,indices in support)
                        dest_contact=any((int(a) in geoms and int(b) in dest) or (int(b) in geoms and int(a) in dest)
                                         for a,b in pairs)
                        details[name][t]=dict(support=support,target_support=goal_support,
                            destination_contact=dest_contact,gravity_load_n=weight,
                            target_predicate=bool(gids and all(pred[x] for x in gids)),
                            all_predicates=bool(pred.all()),held=bool(held[t,j]),touch=bool(touched[t,j]),
                            width=float(np.abs(qpos[t,6:]).sum()),pos=poses[t,j].tolist(),
                            arm=pads[t].tolist(),command_before=float(a[max(t-1,0),6]),
                            orientation_wxyz=data.xquat[body].tolist(),
                            target_joint_qpos=[float(data.qpos[model.jnt_qposadr[k]]) for k in range(model.njnt)
                                if model.jnt_bodyid[k]==body and model.jnt_type[k] in (2,3)])
            result.append(dict(row=r['row'],task=r['task'],episode=r['episode'],goal_defs=goals,
                               archive_terminal_positive=logged['archived_terminal_positive'],
                               terminal_verified_success=logged['terminal_verified_success'],
                               frames=details))
    return result


def main(out):
    rows={r['row']:r for r in lines(RESYNC/'expert_sources.jsonl')}
    eid={(r['task'],r['episode']):i for i,r in rows.items()}
    native={eid[e['task'],e['episode']]:e for e in lines(RESYNC/'expert_native.jsonl')}
    selected=defaultdict(lambda:defaultdict(set))
    for o in lines(V1/'operations.jsonl'):
        if o['source']!='expert' or not o['object']:
            continue
        relevant=('held_continuity_unverified' in o['reasons'] or
                  o['basis']=='release_goal_unverified_or_target_mismatch' or o['task']==9)
        if relevant:
            selected[o['row']][o['object']].update(range(max(0,o['start']-3),min(rows[o['row']]['frames'],o['end']+17)))
    for rid,r in rows.items():
        if r['task']==9:
            selected[rid]['black_book_1'].update(range(r['frames']))
    grouped=defaultdict(list)
    for i,obj in sorted(selected.items()):
        grouped[rows[i]['task']].append((rows[i],obj))
    # Split the heaviest tasks across workers without changing the content.
    jobs=[(pairs[a:a+10],native) for pairs in grouped.values() for a in range(0,len(pairs),10)]
    print('selected Train episodes',len(selected),flush=True)
    with (out/'physical_evidence.jsonl.tmp').open('w') as dest,ProcessPoolExecutor(max_workers=3) as pool:
        for group in pool.map(probe_task,jobs):
            for r in group:dump(dest,r)
    (out/'physical_evidence.jsonl.tmp').rename(out/'physical_evidence.jsonl')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
