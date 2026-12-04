"""Read-only tensor, sealed-route, and executed control audit for V0.5."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import torch
import yaml

import eval_wan_robomaster_v0_closed as ev
from bench_wan_robomaster_v0_vae import (
    ConfiguredCanonicalVideoPreprocessor, LingbotCompatibleVideoBackboneConfig,
    LingbotReferenceAssets, ReferenceAssetsDevicePolicy, ViewPlacement,
)
from idm_book_data import ROOT, VIEWS, write_json
from train_wan_robomaster_v05 import Sampler, region_weights
from wan_robomaster_v0_data import mirror, read, sha, window


def tensor(x, indices=None):
    return dict(shape=list(x.shape), dtype=str(x.dtype), indices=indices)


def read_plan(case, route):
    with np.load(mirror(case['routes'][route]['path']),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def intervals(t, flag):
    bounds=np.r_[0,np.flatnonzero((t[:-1]!=t[1:])|(flag[:-1]!=flag[1:]))+1,len(t)]
    return [(int(a),int(b-1),int(t[a]),bool(flag[a])) for a,b in zip(bounds[:-1],bounds[1:])]


def route_contract(case, route):
    data=read_plan(case,route)
    out=dict(file=str(mirror(case['routes'][route]['path'])),
        fields={k:tensor(v,[0,len(v)-1] if k!='names' else None) for k,v in data.items()},
        names=data['names'].tolist(), reference_controls=len(data['pad'])-1,
        sealed_horizon=case['horizon'], target_and_interaction_intervals=intervals(data['target'],data['phase']))
    out['mask_contract']='target IDs precomputed; actual mask pixels rasterized from current MuJoCo on every chunk'
    out['phase_semantics']='binary interaction flag; stage names such as Carry / Post are derived descriptions, not stored categorical tokens'
    return out


@torch.inference_mode()
def training_shapes(post):
    cfg=yaml.safe_load((ROOT/'ckpt/OpenWAM-VTA-LIBERO10/resolved_config.yaml').read_text())['data']
    place=tuple(ViewPlacement(**r) for r in cfg['view_layout'])
    canonical=ConfiguredCanonicalVideoPreprocessor(place,cfg['canonical_height'],cfg['canonical_width'])
    assets=LingbotReferenceAssets.maybe_load(LingbotCompatibleVideoBackboneConfig(
        pretrained_model_name_or_path=str(ROOT/'ckpt/lingbot-va-base'),load_wan_vae_frontend=True,
        load_text_conditioning=False,reference_assets_device_policy=ReferenceAssetsDevicePolicy.RUNTIME))
    entries=Sampler(post).draw(1,0)
    results=[]
    for source in ('expert','cf'):
        entry=next(e for e in entries if e['row']['source']==source)
        t=entry['anchor']; row=entry['row']; clip=window(row,t)
        raw={p.source_name:torch.from_numpy(clip['views'][v][None])
             for p,v in zip(place,VIEWS,strict=True)}
        video=canonical(raw)
        latent=assets.encode_video(video.video.cuda(),placements=video.placements,reset_cache=True)
        weights=region_weights(entry)
        normalized=weights[:,:,1:]/weights[:,:,1:].mean()
        future=list(range(t+1,t+17)); groups=[[t]]+[future[i:i+4] for i in range(0,16,4)]
        specs={k:tensor(clip['views'][k][0],[t]) for k in VIEWS}
        specs.update(packed_rgb=tensor(video.video,list(range(t,t+17))), history_rgb_shape=None,
            current_proprio=tensor(clip['q'],[t]), four_proprio_slots=tensor(torch.from_numpy(clip['q'])[None,None].expand(1,4,-1),[t]*4),
            mask=tensor(torch.from_numpy(clip['masks'])[None],[t]),
            arm_uv=tensor(torch.from_numpy(clip['arm'][None,1:]).float(),future),
            object_uv=tensor(torch.from_numpy(clip['obj'][None,1:]).float(),future),
            interaction=tensor(torch.from_numpy(clip['interacting'][None,1:]),future),
            packed_gt=tensor(latent,groups),
            current_external_appearance=tensor(latent[:,:,0,:,:8],groups[:1]),
            future_gt_latents=tensor(latent[:,:,1:],groups[1:]),
            fm_loss_mask=tensor(torch.tensor([0,1,1,1,1],dtype=torch.float32)[None,None,:,None,None],groups),
            region_weights=tensor(weights,groups),future_normalized_weight_mean=float(normalized.mean()))
        results.append(dict(source=source, task=row['task'],episode=row['episode'],anchor=t,
            h5=str(row['path']),sample_slots=specs,physical_indices=dict(video='t..t+16',future=future)))
    return results


def pack_inputs(condition, phase, end, target, obs_match,timeline):
    values={name: getattr(condition,name).cpu().numpy()
            for name in ('arm_uv','obj_uv','interacting','masks')}
    info={k:tensor(v,timeline.tolist() if k!='masks' else [int(timeline[0])-1]) for k,v in values.items()}
    info['masks']['positive_pixels']=values['masks'].sum(axis=(2,3)).tolist()
    info['masks']['sha256_by_view']=[hashlib.sha256(v.tobytes()).hexdigest() for v in values['masks'][0]]
    for name in ('arm_uv','obj_uv','interacting'):
        info[name]['values']=values[name].tolist()
    return dict(chunk_start=int(timeline[0])-1,source_indices=timeline.tolist(),target=target,
        interaction_true_indices=timeline[phase].tolist(),last_arm_and_object_world_m=end,
        stored_observation_exact=obs_match,fields=info)


def replay_inputs(post, case, route, desired, out):
    plan=read_plan(case,route)
    folder=post/'val_step2000'/case['kind']/f"{case['task']}_{case['demo']}"/str(route)
    contact_log=read(folder/'contacts.json')
    mode=SimpleNamespace(device=torch.device('cpu'))
    env=ev.make_env({**case,'bddl':str(mirror(case['bddl']))})
    try:
        start=ev.ClosedStart(env,case)
        obs=start.restore(env)
        geom=ev.Geometry(env)
        cal=ev.camera(env)
        report=[]; masks=[]
        with np.load(folder/'trace.npz',allow_pickle=False) as trace:
            by_start={int(t):i for i,t in enumerate(trace['video_at'])}
            videos=trace['real']
            for t in range(max(desired)+1):
                if t in desired:
                    current=ev.packed(ev.extract_libero_rollout_observation(obs))
                    rgb=np.array_equal(current,videos[by_start[t],0])
                    assert rgb, (folder,t,'recorded control replay RGB differs')
                    condition,_=ev.motion_at(mode,geom,plan,t,cal)
                    timeline=np.minimum(np.arange(t+1,t+17),len(plan['pad'])-1)
                    phase=plan['phase'][timeline]
                    targets=plan['target'][timeline]
                    which=int(targets[phase][0]) if phase.any() else int(targets[0])
                    name=str(plan['names'][which]) if which>=0 else None
                    end={k:plan[k][timeline[-1]].tolist() for k in ('pad','object')}
                    report.append(pack_inputs(condition,phase,end,name,bool(rgb),timeline))
                    masks.append(condition.masks.cpu().numpy()[0])
                if t<max(desired):
                    obs,_,_,_=env.step(np.asarray(contact_log[t]['action'],dtype=float))
        f=out/f"{case['kind']}_{case['task']}_{case['demo']}_{route}_reconstructed_masks.npz"
        np.savez_compressed(f,mask=np.asarray(masks),starts=np.asarray(desired))
        return dict(case=[case['kind'],case['task'],case['demo'],route],masks=str(f),
            origin='recorded controls, deterministically replayed and RGB verified; original motion_at with no model denoising',
            chunks=report)
    finally:
        env.close()


def audit(base,post,out):
    cases=ev.lockfile(base)
    order=lambda task,demo:next(c for c in cases if (c['kind'],c['task'],c['demo'])==('order',task,demo))
    sample=training_shapes(post)
    plan=[route_contract(order(4,7),i) for i in (0,1)]
    steps=replay_inputs(post,order(4,7),0,(0,16,32),out)
    fail=replay_inputs(post,order(8,5),0,(64,80),out)
    rows=read(post/'val_step2000/order/8_5/0/contacts.json')
    fail['preceding_window']=[dict(step=r['t'],**r['targets']['porcelain_mug_1']) for r in rows[48:64]]
    payload=dict(training_samples=sample,order_4_7_routes=plan,consecutive_injector=steps,post_failed_grasp=fail)
    write_json('contract_audit.json',payload,out)
    print(json.dumps(payload,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=ArgumentParser()
    for key in ('base','post','out'):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    audit(a.base.resolve(),a.post.resolve(),a.out.resolve())
