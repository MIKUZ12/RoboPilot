"""Paired flow-loss check on the same held-out branch videos and diffusion draws."""
import argparse,json
from dataclasses import replace
import numpy as np
import torch
from open_wam.evals.libero_policy_runtime import load_libero_policy_runtime
from run_vta_val_baseline import producer_options
from test_vta_trajectory_injector import TrajectoryInjector
from train_vta_tracks import one_loss,adapters
from vta_tracks_data import Tracks,OUT,VIEWS
from idm_book_data import write_json


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',type=int,required=True);parser.add_argument('--step',type=int,required=True)
    args=parser.parse_args()
    opt=replace(producer_options(),set_overrides=("inference.guidance_scale=1.0","training.enabled_objectives=[latent]"))
    rt=load_libero_policy_runtime(opt);pipe=rt.pipeline.eval().requires_grad_(False);dev=rt.runtime_device
    db=Tracks();mod=TrajectoryInjector().to(dev)
    assets=pipe.visual_tower.frontend.reference_assets
    text=assets.encode_text(("",),device=dev,dtype=torch.bfloat16).detach().clone()
    items=[]
    for pair in json.loads((OUT/'panel.json').read_text())['pairs']:
        for ep in pair['ids']:
            case=('cf',pair['task'],ep,0,0,False);path=OUT/f'val_flow_inputs/{ep}.pt';path.parent.mkdir(exist_ok=True)
            if not path.exists():
                q,a,views=db.clip('cf',pair['task'],ep,0)
                cb=pipe.canonicalize({n:torch.from_numpy(views[k]) for n,k in zip(rt.config.data.camera_names,VIEWS,strict=True)})
                z=assets.encode_video(cb.video.to(dev),placements=cb.placements,reset_cache=True).detach()
                torch.save(dict(z=z.cpu(),q=torch.from_numpy(q),a=torch.from_numpy(a),case=case),path)
            items.append((case,path))
    states={}
    for key in ('base','conditioned','dropped'):
        if key=='conditioned':
            ck=torch.load(OUT/f'stage{args.stage}/step{args.step}.pt',map_location='cpu',weights_only=True)
            mod.load_state_dict(ck['injector'])
            if args.stage==2:adapters(pipe).load_state_dict(ck['lora'])
        results=[]
        for i,(case,path) in enumerate(items):
            for r in range(3):
                torch.manual_seed(12300+10*i+r)
                if key=='dropped':
                    # Preserve cached sample identity; suppress only the external condition.
                    from unittest.mock import patch
                    from train_vta_tracks import gaussian
                    with patch('train_vta_tracks.gaussian',lambda *a,**kw:torch.zeros_like(gaussian(*a,**kw))):
                        value=one_loss(rt,mod,db,case,text,path)
                else:value=one_loss(rt,mod,db,case,text,path)
                results.append(float(value))
        states[key]=results
    write_json(f'paired_flow_{args.step}.json',dict(means={k:np.mean(v) for k,v in states.items()},raw=states),OUT/f'stage{args.stage}')
    db.close()


if __name__=='__main__':main()
