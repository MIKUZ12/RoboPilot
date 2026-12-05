"""Compare native and V2 schedules at identical observation/noise on canonical Train."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image,ImageDraw
import torch

from open_wam.evals.video_artifacts import decode_latent_video_chunks,to_uint8
from open_wam.models.common.flow_inference import build_video_flow_match_inference_scheduler
from wan_v2_network import build,encode
from wan_v2_spatial import Intent,path_features,sample_video,sigma_nodes
from wan_v2_train_geometry import INDEX,pad_positions,project


@torch.no_grad()
def run(out):
    torch.manual_seed(173);device=torch.device('cuda')
    cfg,pipe,video,act=build(out,device,report=True)
    row=next(r for r in json.loads(INDEX.read_text())['records'] if r['source']=='cf')
    with h5py.File(row['path']) as f:
        t=0;q=f['proprio'][t]
        views={name:torch.from_numpy(f[k][t:t+1][None]) for name,k in zip(cfg.data.camera_names,('agentview_rgb','eye_in_hand_rgb'),strict=True)}
        current,ok=project(pad_positions(q),f['camera_position'][0,0],f['camera_rotation'][0,0],f['camera_fovy'][0])
        def tensor(a):return torch.as_tensor(np.asarray(a),device=device,dtype=torch.float32)[None]
        c=Intent(tensor(path_features(f['arm_uv'][:])),tensor(np.zeros((1,128,128))),tensor([1,0]),tensor(q),tensor(current),tensor(ok))
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        anchor=encode(pipe,views,device);noise=torch.randn_like(anchor.expand(-1,-1,4,-1,-1))
        def forward(z,t,*,capture):return video(anchor,z,t,c,capture=capture)
        _,k1=sample_video(forward,noise,prefix_only=True)
        v2,k2=sample_video(forward,noise)
        errors=[max((a.float()-b.float()).abs().max().item() for a,b in zip(x,y,strict=True)) for x,y in zip(k1,k2,strict=True)]
        assert max(errors)==0
        native=build_video_flow_match_inference_scheduler(training_config=cfg.training,inference_config=cfg.inference)
        z=noise
        for t in native.timesteps:
            flow,_=forward(z,t.to(device).expand(1,4),capture=False)
            z=native.step(flow,t,z)
        mosaic=Image.new('RGB',(256*5,2*(128+19)))
        draw=ImageDraw.Draw(mosaic)
        for j,(label,future) in enumerate((('native',z),('v2',v2))):
            latent=torch.cat((anchor,future),dim=2)
            frames=np.concatenate([to_uint8(decode_latent_video_chunks(pipe,[view.contiguous()],decode_device=device))
                               for view in latent.chunk(2,dim=-1)],axis=2)
            for n,t in enumerate([0,4,8,12,16]):
                x=n*256;y=j*147;draw.text((x,y),f'{label} obs={t} latent={n}')
                mosaic.paste(Image.fromarray(frames[t]),(x,y+19))
        mosaic.save(out/'train_schedule_comparison.jpg')
        result=dict(train_episode=row['episode'],kv_max_abs=errors,u=sigma_nodes()[0].tolist(),sigma=sigma_nodes()[1].tolist(),
                    native_sigma=native.sigmas.tolist(),video_fwd_count=20,new_action_parameters=sum(p.numel() for p in act.parameters()),
                    video_trainable=sum(p.numel() for p in video.parameters() if p.requires_grad))
        (out/'video_contract.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);run(parser.parse_args().out)
