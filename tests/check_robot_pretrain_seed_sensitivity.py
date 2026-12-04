"""Hold each checkpoint fixed and test the apparent two-mode sampling on consecutive unseen seeds."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import vta_cf_ablation as core
import vta_robot_pretrain_ablation as robot
from vta_cf_ablation_data import SINGLE

def main(dst,which,arm):
    base=robot.CONTROL if which=='libero' else dst
    out=dst/'seed_sensitivity'/which/arm
    out.mkdir(parents=True,exist_ok=True)
    def probe(job):
        frozen=torch.load(base/'single'/arm/'checkpoint_0500.pt',map_location=job.dev,weights_only=True)
        job.mod.load_state_dict(frozen['injector']);job.lora.load_state_dict(frozen['video_qv'])
        job.out=out
        samples=job.inputs(SINGLE)[1]
        # Schedule audit only; no model parameter update.
        core.Experiment.audit(job,samples)
        job.opt=None
        for seed in range(174,182):
            job.evaluate_one(SINGLE,500,seed,'train',())
        job.db.close()
    if which=='robot':
        with patch.object(core.Experiment,'run',probe):robot.run(dst,'single',arm)
    else:
        job=core.Experiment(base,'single',arm);probe(job)

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
