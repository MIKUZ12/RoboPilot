"""CPU-only extraction of real training windows and rendering of injector inputs."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import subprocess
import tarfile

import h5py
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

from bench_wan_robomaster_v0_vae import (
    ConfiguredCanonicalVideoPreprocessor, LingbotCompatibleVideoBackboneConfig,
    LingbotReferenceAssets, ReferenceAssetsDevicePolicy, ViewPlacement,
)
from idm_book_data import ROOT, VIEWS, write_json
from probe_wan_robomaster_replay import read_member
from pilot_wan_robomaster_rebuild import target_window
from train_wan_robomaster_v05 import Sampler, region_weights
from wan_robomaster_v0_data import PHASE, mirror, read, window
from wan_robomaster_spatial import Motion, SpatialInjector


def describe(array):
    return dict(shape=list(array.shape),dtype=str(array.dtype))


def choose(post, records):
    stage_map={}
    exact_batches={}
    for f in sorted(post.glob('rank0_0000_*.jsonl')):
        with f.open() as lines:
            for line in lines:
                info=json.loads(line)
                if info['step']==1:
                    exact_batches['V05_step1_rank0']=info
                for e in info['examples']:
                    source,phase=e['source'],PHASE[e['phase']]
                    key=(source,phase)
                    if phase!='post' and key not in stage_map:
                        stage_map[key]=(e,info['step'])
                    key=(source,'cross_phase')
                    if key not in stage_map and phase in ('grasp','release'):
                        row=records[(source,e['task'],e['episode'])]
                        flag=window(row,e['t'])['interacting'][1:]
                        if np.any(flag[:-1]!=flag[1:]):
                            stage_map[key]=(e,info['step'])
                if len(stage_map)>=11:
                    return stage_map,exact_batches
    return stage_map,exact_batches


def schema(file):
    return {k:describe(v) for k,v in file.items() if isinstance(v,h5py.Dataset)}


def selected_target(h5,row,t):
    names=[n.decode() for n in h5['names'][:]]
    index=target_window(h5['phase'][:],t,names,row.get('object_name'))
    return names,index,names[index] if index>=0 else None


def weight_arrays(entry):
    w=region_weights(entry)
    valid=np.asarray([0,1,1,1,1],dtype=np.float32).reshape(1,1,5,1,1)
    return w,w*valid/w[:,:,1:].mean(),valid


@lru_cache
def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)


def visualize(out,key,record,arrays):
    rgb=arrays['rgb']; mask=arrays['mask'][0]
    t=record['anchor']; flags=arrays['interaction'][0]
    ww=1320; hh=1100
    canvas=Image.new('RGB',(ww,hh),'#f0f4f7')
    draw=ImageDraw.Draw(canvas)
    ink='#182d3f'; annot='#43576b'
    def label(x,y,msg,s=17):
        draw.text((x,y),msg,font=font(s),fill=ink)
    label(18,12,f"{record['source'].upper()} {record['episode']}  |  Task {record['task']}  |  {key}  |  t={t}",25)
    label(18,46,f"Target: {record['target']}   |   Amber: arm    Blue: object   |   Phase 1 selects object",17)
    x=18
    for title,img in (
        ('Current external',rgb[0,0]),('Current wrist',rgb[0,1]),
        ('Arm mask',np.repeat((mask[0]*255).astype(np.uint8)[...,None],3,axis=2)),
        ('Object mask',np.repeat((mask[1]*255).astype(np.uint8)[...,None],3,axis=2))):
        label(x,76,title,15)
        canvas.paste(Image.fromarray(img).resize((144,144),Image.Resampling.NEAREST),(x,96))
        x+=163
    label(681,76,'External trajectory | frame offsets +1...+16',16)
    xy=(681,96)
    canvas.paste(Image.fromarray(rgb[0,0]).resize((144,144),Image.Resampling.BICUBIC),xy)
    for points,col in ((arrays['arm_uv'][0],'#ffbd53'),(arrays['object_uv'][0],'#60ccff')):
        pts=np.asarray(xy)+points*144/128
        if col=='#60ccff' and record['target'] is None:
            continue
        draw.line([tuple(x) for x in pts.clip([681,96],[824,239])],fill=col,width=2)
        for i,(u,v) in enumerate(pts):
            if 683<=u<=822 and 98<=v<=237:
                r=4 if (i+1)%4==0 else 2
                draw.ellipse((u-r,v-r,u+r,v+r),fill=col,outline=ink)
                if r==4:draw.text((u+4,v-10),str(i+1),font=font(11),fill=col,stroke_width=1,stroke_fill=ink)
    label(850,99,'DT time: current latent 0',17)
    label(850,130,'GT RGB begins below at t+1.',16)
    label(850,159,'Heat maps display two phase channels',15)
    label(850,183,'for each physical subframe (8 x 8).',15)
    features=arrays['encoder_input'][0].reshape(4,26,4,8,8)
    for l in range(4):
        y=263+l*205
        idx=1+l*4; timesteps=list(range(t+idx,t+idx+4))
        draw.rounded_rectangle((12,y-4,ww-12,y+190),radius=10,fill='white')
        label(22,y+14,f'Latent {l+1}',20)
        label(22,y+45,f't={timesteps[0]}..{timesteps[-1]}',16)
        label(22,y+87,'GT RGB',15)
        label(22,y+143,'Condition',15)
        for s in range(4):
            k=idx+s;x=163+s*280
            label(x,y+8,f'{t+k}  |  phase={int(flags[k-1])}  |  subframe={s}',15)
            raw=np.concatenate([rgb[k,0],rgb[k,1]],axis=1)
            canvas.paste(Image.fromarray(raw).resize((192,96),Image.Resampling.BICUBIC),(x,y+34))
            arm,obj=features[s,24:26,l]
            heat=(np.stack([arm,.52*arm+.64*obj,obj],axis=-1)*255).clip(0,255).astype(np.uint8)
            canvas.paste(Image.fromarray(heat).resize((52,52),Image.Resampling.NEAREST),(x,y+133))
    path=out/f'{key}.jpg'
    canvas.save(path,quality=94,optimize=True)
    movie=out/f'{key}_future_dual.mp4'
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    with subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-r','20','-s','512x290','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-threads','1',
        '-movflags','+faststart',str(movie)],stdin=subprocess.PIPE) as proc:
        for i in range(17):
            img=Image.new('RGB',(512,290),'#132325')
            caption=ImageDraw.Draw(img)
            latent=0 if i==0 else (i-1)//4+1
            annotation=f't={t+i} | latent {latent} | phase {int(flags[i-1])}' if i else f't={t} | current latent 0'
            caption.text((8,7),annotation,font=font(17),fill='white')
            img.paste(Image.fromarray(np.concatenate((rgb[i,0],rgb[i,1]),axis=1)).
                       resize((512,256),Image.Resampling.BICUBIC),(0,34))
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    return dict(figure=path.name,video=movie.name)


def fully_audit(v0,post,out):
    torch.set_num_threads(3)
    idx=read(post/'train_index.json')['records']
    by={(r['source'],r['task'],r['episode']):r for r in idx}
    stages,batches=choose(post,by)
    counts=Counter((r['source'],PHASE[p]) for r in idx for _,_,_,p in r['windows'])
    raw_v0=sorted(v0.glob('rank0_0025_*.jsonl'))[-1]
    batches['V0_step26_rank0']=json.loads(raw_v0.open().readline())
    def metadata(e):
        row=by[(e['source'],e['task'],e['episode'])]
        t=e['t']
        with h5py.File(mirror(row['path']),'r') as file:
            labels,index,name=selected_target(file,row,t)
            bit=file['phase'][t+1:t+17,index]==2 if index>=0 else np.zeros(16,dtype=bool)
        phase=e.get('phase',None)
        return dict(task=e['task'],episode=e['episode'],start=t,end=t+16,source=e['source'],object=name,
            phase=PHASE[phase] if isinstance(phase,int) else phase,interaction_true=int(bit.sum()),
            mm=e['mm'],slot=e.get('stratum',e.get('label')),third=e['third'])
    for b in batches.values():
        b['samples_with_target']=[metadata(x) for x in b['examples']]
    write_json('batch_examples.json',batches,out)
    config=yaml.safe_load((ROOT/'ckpt/OpenWAM-VTA-LIBERO10/resolved_config.yaml').read_text())['data']
    placements=tuple(ViewPlacement(**j) for j in config['view_layout'])
    pre=ConfiguredCanonicalVideoPreprocessor(placements,128,256)
    assets=LingbotReferenceAssets.maybe_load(LingbotCompatibleVideoBackboneConfig(
        pretrained_model_name_or_path=str(ROOT/'ckpt/lingbot-va-base'),load_wan_vae_frontend=True,
        load_text_conditioning=False,reference_assets_device_policy=ReferenceAssetsDevicePolicy.CPU_OFFLOAD))
    payload=torch.load(post/'checkpoint_2000.pt',map_location='cpu',weights_only=True,mmap=True)
    enc=SpatialInjector().eval().requires_grad_(False)
    enc.load_state_dict(payload['injector'],strict=True)
    stage_data=[]
    sample_schemas={}
    photo={('expert','grasp'),('expert','release'),('cf','free'),('cf','cross_phase')}
    sampler=Sampler(post)
    for (source,kind),(e,step) in sorted(stages.items()):
        t=e['t']; row=by[(source,e['task'],e['episode'])]
        with h5py.File(mirror(row['path']),'r') as f:
            names,index,name=selected_target(f,row,t)
            # For experts this archive already applies the raw action[t+1] offset.
            actions=f['actions'][t:t+16]
            full_q=f['proprio'][t:t+17]
            raw_stage=f['phase'][t:t+17]
            objects=f['objects'][t:t+17]
            pad=f['arm_xyz'][t:t+17]
            touched=f['touched'][t:t+17]
            held=f['held'][t:t+17]
            if source not in sample_schemas:
                info=json.loads(f.attrs['provenance'])
                sample_schemas[source]=dict(canonical=schema(f),path=str(row['path']),
                                            provenance_fields=list(info))
                if source=='expert':
                    with h5py.File(mirror(row['raw']),'r') as g:
                        demo=g[f"data/demo_{row['episode']}"]
                        sample_schemas[source]['original']=dict(top=schema(demo),obs=schema(demo['obs']),
                            attributes={k:describe(v) if isinstance(v,np.ndarray) else type(v).__name__
                                        for k,v in demo.attrs.items()},file=str(row['raw']))
                else:
                    metadata=info['branch']
                    cf=ROOT/'dataset/LIBERO-CF64k'
                    with tarfile.open(cf/metadata['shard'],'r:') as shard:
                        raw_bytes=shard.extractfile(metadata['path']).read()
                    from io import BytesIO
                    with np.load(BytesIO(raw_bytes),allow_pickle=False) as data:
                        sample_schemas[source]['original']={k:describe(data[k]) for k in data.files}
        clip=window(row,t)
        source_entry=dict(row=row,anchor=t)
        weights,normalized,valid=weight_arrays(source_entry)
        p=pre({place.source_name:torch.from_numpy(clip['views'][name][None])
               for place,name in zip(placements,VIEWS,strict=True)})
        motion=Motion(torch.from_numpy(clip['masks'][None]),torch.from_numpy(clip['arm'][None,1:]).float(),
                      torch.from_numpy(clip['obj'][None,1:]).float(),torch.from_numpy(clip['interacting'][None,1:]))
        with torch.inference_mode():
            z=assets.encode_video(p.video,placements=p.placements,reset_cache=True)
            assert z.shape==(1,48,5,8,16)
            captured={}
            def hook(module, args, output):
                captured['appearance_input']=args[0].numpy()
                captured['appearance_output']=output.numpy()
            def pre_encoder(module, args):
                captured['encoder_input']=args[0].numpy()
            def enc_output(module, args, result):
                captured['encoder_output']=result.numpy()
            hooks=[enc.appearance.register_forward_hook(hook),enc.encoder.register_forward_pre_hook(pre_encoder),
                   enc.encoder.register_forward_hook(enc_output)]
            try:
                encoded=enc(z[:,:,0,:,:8],motion)
            finally:
                for h in hooks:h.remove()
            output=[head(encoded).numpy() for head in enc.output]
        latent_indices=[list(range(t+g*4-3,t+g*4+1)) for g in range(1,5)]
        arrays=dict(rgb=np.stack([clip['views'][v] for v in VIEWS],axis=1),
                    mask=motion.masks.numpy(),arm_uv=motion.arm_uv.numpy(),object_uv=motion.obj_uv.numpy(),
                    interaction=motion.interacting.numpy(),raw_object_phase=raw_stage,raw_proprio=full_q,
                    aligned_actions=actions,objects_world=objects,pad_world=pad,touched=touched,held=held,
                    region_weights=weights,normalised_region_weights=normalized,loss_frame_mask=valid,
                    gt_latents_bf16_bits=z.contiguous().view(torch.uint16).numpy(),
                    encoded_tokens=encoded.numpy(),**captured)
        entry=next(k for k in sampler.draw(step,0) if k['row']['episode']==row['episode']
                         and k['row']['source']==source and k['row']['task']==row['task'] and k['anchor']==t)
        noise_idx=int(np.random.default_rng(entry['noise_seed']).integers(1000))
        u=1.-noise_idx/1000
        sigma=5*u/(1+4*u)
        d=dict(source=source,kind=kind,task=e['task'],episode=e['episode'],anchor=t,exposure_step=step,
            target=name,targets=names,all_shapes={k:describe(x) for k,x in arrays.items()},
            latent_runtime_dtype=str(z.dtype),latent_raw_time_groups=[[t],*latent_indices],
            expert_state_indices=[t+1,t+17] if source=='expert' else None,
            raw_action_indices=[t+1,t+16] if source=='expert' else [t,t+15],
            physical_indices=[t,t+16],condition_indices=[t+1,t+16],interaction_flags=arrays['interaction'][0].tolist(),
            gripper_commands=actions[:,6].tolist(),gt_future_latent=describe(z[:,:,1:]),
            injector_head_residual_per_layer={str(l):dict(**describe(a),l2=float(np.linalg.norm(a)))
                                               for l,a in zip(enc.layers,output,strict=True)},
            noise_seed=entry['noise_seed'],sampled_noise_grid_id=noise_idx,calculated_sigma_fp64=sigma,
            reconstruction='actual logged sample; frozen CPU BF16 VAE, CPU float32 injector. Noise decision/value not recovered.',
            sample_file=f'{source}_{kind}.npz')
        s=out/d['sample_file']; np.savez_compressed(s,**arrays)
        if (source,kind) in photo:d.update(visualize(out,f'{source}_{kind}',d,arrays))
        stage_data.append(d)
        print(source,kind,row['episode'],t,name,describe(z),flush=True)
    write_json('sample_evidence.json',dict(samples=stage_data,available_window_counts=[[list(k),v] for k,v in sorted(counts.items())],
        schemas=sample_schemas,vae_parameters=sum(p.numel() for p in assets.vae.parameters())),out)


if __name__=='__main__':
    cli=ArgumentParser()
    for key in ('v0','post','out'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    fully_audit(args.v0,args.post,args.out)
