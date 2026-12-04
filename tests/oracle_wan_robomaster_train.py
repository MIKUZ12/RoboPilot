"""Physically execute Frozen A actions conditioned on synchronized oracle futures."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from idm_book_data import VIEWS, write_json
from idm_book_policy import FrozenIDM
from idm_book_sim import state8
from pilot_wan_robomaster_rebuild import (VERSION, CAMERAS, control_state, initialize_cf, physics,
    set_control_state, set_physics, synchronize)
from probe_wan_robomaster_replay import read_member, render
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks
from wan_robomaster_geometry import scene


def cosine(a,b):
    return float(a@b/max(float(np.linalg.norm(a)*np.linalg.norm(b)),1e-12))


def response(a,b):
    return float(a@b/max(float(b@b),1e-12))


def vae_alignment(model,clip):
    current={k:v[0,::-1] for k,v in clip.items()}
    z=model.encode(current,{k:v[1:,::-1] for k,v in clip.items()})
    assert z.shape==(1,48,5,8,16)
    records=[]
    for count in (0,4,8,12):
        prefix=model.encode(current,{k:v[1:count+1,::-1] for k,v in clip.items()})
        assert prefix.shape[2]==1+count//4
        error=float((prefix-z[:,:,:prefix.shape[2]]).abs().max())
        assert error==0.,(count,error)
        records.append(dict(future_rgb_frames=count,latent_frames=prefix.shape[2],max_abs=error))
    return z,records


def run_branch(env,model,boundary,controls,folder):
    obs=initialize_cf(env,boundary)
    initial=state8(obs)
    log=[]
    actual=[initial[:3]]
    targets=[initial[:3]]
    for t in range(0,len(controls),16):
        q=state8(obs)
        snapshot=physics(env)
        controllers=control_state(env)
        images={k:[render(env,c)] for k,c in zip(VIEWS,CAMERAS,strict=True)}
        expected=[q[:3]]
        for u in controls[t:t+16]:
            env.step(u)
            obs=synchronize(env)
            expected.append(state8(obs)[:3])
            for k,c in zip(VIEWS,CAMERAS,strict=True):
                images[k].append(render(env,c))
        set_physics(env,snapshot)
        set_control_state(env,controllers)
        obs=env.env._get_observations(force_update=True)
        assert np.array_equal(physics(env),snapshot),t
        assert np.max(np.abs(state8(obs)-q))<1e-7,t
        captured={k:np.asarray(images[k]) for k in VIEWS}
        for k,c in zip(VIEWS,CAMERAS,strict=True):
            assert np.array_equal(render(env,c),captured[k][0]),(k,t)
        # FrozenIDM.encode accepts raw renderer rows. The capture is upright.
        if t==0:
            z,prefix_checks=vae_alignment(model,captured)
            write_json('vae_prefix_audit.json',prefix_checks,folder)
        else:
            z=model.encode({k:v[0,::-1] for k,v in captured.items()},{k:v[1:,::-1] for k,v in captured.items()})
        assert z.shape==(1,48,5,8,16)
        action=model.infer(z,q,'A',chunk=t//16)
        for u in np.clip(action,-1,1):
            env.step(u)
            obs=synchronize(env)
            actual.append(state8(obs)[:3])
        targets.extend(expected[1:])
        want=np.asarray(expected[-1]-expected[0])
        got=np.asarray(actual[-1]-actual[t])
        log.append(dict(start=t,oracle_world_delta_m=want.tolist(),executed_world_delta_m=got.tolist(),
                        action_cos=cosine(action[:,:3].sum(0),controls[t:t+16,:3].sum(0)),
                        world_follow_cos=cosine(got,want),world_response=response(got,want),
                        success_at_boundary=bool(env.check_success()),
                        actual_actions=action.tolist(),oracle_actions=controls[t:t+16].tolist()))
        if t in (0,16,48,96):
            img=Image.new('RGB',(128*5,294))
            draw=ImageDraw.Draw(img)
            for row,k in enumerate(VIEWS):
                draw.text((5,row*147+2),f'{k}, oracle future conditioned on actual execution at {t}',fill='white')
                for col,i in enumerate((0,4,8,12,16)):
                    img.paste(Image.fromarray(captured[k][i]),(col*128,row*147+18))
            img.save(folder/f'oracle_t{t:03d}.jpg',quality=91)
            if t==0:
                np.savez(folder/'initial.npz',**captured,first_latent=z[:,:,:1].cpu().float().numpy())
    return dict(initial=initial.tolist(),controls=len(actual)-1,oracle_eef_m=np.asarray(targets).tolist(),
                actual_eef_m=np.asarray(actual).tolist(),chunks=log)


def choose(pairs):
    eligible=[p for p in pairs if p['eligible_b1']]
    assert eligible,'No valid B1 sibling pair in pilot'
    preferred=next((p for p in eligible if set(p['branches'])=={43034,47799}),None)
    if preferred is None:
        preferred=max(eligible,key=lambda p:p['branch_divergence_px'])
    other=[p for p in eligible if p['task']!=preferred['task']]
    return [preferred]+([max(other,key=lambda p:p['branch_divergence_px'])] if other else [])


def run(root):
    pilot=root/VERSION
    manifest=json.loads((pilot/'manifest.json').read_text())
    cache={e['branch']['sample_id']:e for e in manifest['branches']}
    db=Tracks()
    verify_split(db)
    chosen=choose(manifest['pairs'])
    model=FrozenIDM()
    model.rt.pipeline.eval().requires_grad_(False)
    assert all(not p.requires_grad for p in model.rt.pipeline.parameters())
    results=[]
    try:
        alignments=[]
        for task in sorted({e['branch']['task_id'] for e in manifest['branches']}):
            row=next(e for e in manifest['branches'] if e['branch']['task_id']==task)
            panel=next((p for p in row['panels'] if p['phase'].count('INTERACT')>0),row['panels'][0])
            t=panel['t']
            with np.load(row['npz']) as clip:
                _,checks=vae_alignment(model,{k:clip[k][t:t+17] for k in VIEWS})
            alignments.append(dict(task=task,branch=row['branch']['sample_id'],start=t,checks=checks,panel=panel['path']))
        write_json('three_task_vae_alignment.json',alignments,root)
        for pair in chosen:
            assert all(ep in db.splits['train']['samples'] for ep in pair['branches'])
            task=pair['task']
            branches=[]
            initial=[]
            sources=[]
            for ep in pair['branches']:
                row=cache[ep]
                boundary,=read_member(db.cf,row['context'],('simulator_state',))
                case=root/'train_frozen_a_oracle'/f'{task}_{ep}'
                case.mkdir(parents=True,exist_ok=False)
                env=scene(db.paths[task])
                try:
                    with np.load(row['npz']) as replay:
                        r=run_branch(env,model,boundary,replay['actions'],case)
                        with np.load(case/'initial.npz') as init:
                            assert all(np.array_equal(init[k],replay[k][:17]) for k in VIEWS)
                            initial.append(init['first_latent'])
                finally:
                    env.close()
                branches.append(r)
                write_json('trajectory.json',r,case)
                sources.append(str(case))
            assert np.array_equal(*initial)
            gt,live=[[np.asarray(b['chunks'][0][v]) for b in branches] for v in ('oracle_world_delta_m','executed_world_delta_m')]
            delta_gt=gt[0]-gt[1]
            delta_live=live[0]-live[1]
            pair_cos=cosine(delta_live,delta_gt)
            pair_response=response(delta_live,delta_gt)
            own=[cosine(a,b) for a,b in zip(live,gt,strict=True)]
            cross=[cosine(a,b) for a,b in zip(live,gt[::-1],strict=True)]
            passed=bool(pair_cos>=.5 and pair_response>=.25 and (np.array(own)>np.array(cross)).all())
            results.append(dict(**pair,sources=sources,closed_loop_initial_pair_cos=pair_cos,
                                closed_loop_initial_pair_response=pair_response,
                                closed_loop_initial_own_cos=own,closed_loop_initial_cross_cos=cross,
                                final_separation_m=float(np.linalg.norm(np.asarray(branches[0]['actual_eef_m'][-1])-branches[1]['actual_eef_m'][-1])),
                                actual_controls=[x['controls'] for x in branches],passed=passed))
            print('oracle result',results[-1],flush=True)
    finally:
        db.close()
    write_json('train_frozen_a_oracle_metrics.json',dict(seed=173,results=results,
        protocol='Re-fork the true current physics at every 16-action chunk; feed freshly rendered future from fixed branch controls; physically execute Frozen A actions.'),root)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
