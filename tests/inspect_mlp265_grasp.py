"""Read-only checkpoint replay on the three locked LIBERO Val observations."""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from b1_mlp265 import CapacityB1, LearnedTokenInjector
from diagnose_b1_place import ROOT
from eval_b1_mixed import closed
import run_vta_val_baseline as native
import vta_robot_pretrain_ablation as robot
import vta_sibling_probe as sibling
from vta_val_reference import check_val

MLP = ROOT/'experiments/b1-mlp265-OnC6F7o7'
EPISODES = (14,22,43)


def main(root,ep):
    check_val(ep)
    worker=root/f'worker_{ep}'
    worker.mkdir(exist_ok=True)
    manifest=worker/'manifest.json'
    if not manifest.exists():
        manifest.symlink_to(MLP/'manifest.json')
    def run(job):
        job.root=root
        for step in (1000,1500,2000) if ep==22 else (1000,1500):
            if step==2000:
                job.root=root/'panel_replay'
            payload=torch.load(MLP/f'multi/B1/checkpoint_{step:04d}.pt',map_location=job.dev,weights_only=True)
            assert payload['step']==step
            job.mod.load_state_dict(payload['injector'])
            job.lora.load_state_dict(payload['video_qv'])
            del payload
            job.mod.eval().requires_grad_(False)
            job.lora.eval().requires_grad_(False)
            assert all(not p.requires_grad for p in job.rt.pipeline.parameters())
            assert all(not p.requires_grad for p in job.comp.runtime.pipeline.parameters())
            with patch.object(native,'SEED',173):
                closed(job,step,1.,ep,max_steps=48 if step==2000 else None,grasp_panels=ep in (14,22))
        job.db.close()
    with patch.object(robot,'RobotExperiment',CapacityB1),patch.object(sibling,'TokenInjector',LearnedTokenInjector), \
         patch.object(CapacityB1,'run',run):
        robot.run(worker,'multi','B1')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('demo',choices=EPISODES,type=int)
    a=ap.parse_args()
    main(a.root,a.demo)
