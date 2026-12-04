"""Run the original pure CF B1 loop on the locked 265-pair training panel."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from diagnose_b1_place import read
from eval_b1_mixed import closed
from idm_book_data import ROOT, VIEWS
from vta_cf_ablation import Experiment
from vta_cf_ablation_data import motion, save, verify_split
import vta_robot_pretrain_ablation as robot
from vta_tracks_data import Tracks

MIXED = ROOT / 'experiments/b1-mixed-xhjWiqIK'
REFERENCE = ROOT / 'experiments/vta-robot-pretrained-hNaUbBe6'
CHECKPOINTS = (1000, 2000, 3000)
SEEDS = (173, 271, 409)


def setup(root):
    data = read(MIXED/'manifest.json')
    train = data['train']
    val = data['val']
    previous = read(REFERENCE/'manifest.json')
    assert [(r['context'],r['ids']) for r in val] == [(r['context'],r['ids']) for r in previous['val']]
    assert len(train)==265 and len({p['context'] for p in train})==180 and {p['task'] for p in train}==set(range(10))
    db=Tracks()
    verify_split(db)
    for split,rows in [('train',train),('val',val)]:
        for p in rows:
            assert p['context'] in db.splits[split]['contexts']
            assert all(ep in db.splits[split]['samples'] for ep in p['ids'])
            assert all(db.samples[ep]['context_id']==p['context'] and db.samples[ep]['task_id']==p['task'] for ep in p['ids'])
            if split=='train':
                assert all((MIXED/f'cf_latents/{ep}.pt').is_file() for ep in p['ids'])
                p['eval_key']='ctx{}_{}-{}'.format(p['context'],*p['ids'])
    assert len({p['eval_key'] for p in train})==265
    panel_ids=np.random.default_rng(173).choice(len(train),size=32,replace=False)
    save(root/'manifest.json',dict(train=train,val=val,train_probe=[train[int(i)] for i in panel_ids],
        train_source=str(MIXED/'manifest.json'),train_probe_seed=173,
        proof='Train, Val, Test are disjoint by parents, contexts, samples, experts, family and simulator reset. Test checks use only metadata.'))
    save(root/'protocol.json',dict(base=str(robot.MODEL),checkpoints=CHECKPOINTS,seed_schedule=7331,
        seeds=SEEDS,trajectories_dropout=0,expert_slots=0,cf_pairs_per_update=4,batch=8,
        cfg=1.,sigma_gate=.7,lambda_cf=1.,training_seed_first=17001,lr_encoder=1e-4,lr_lora=3e-5,
        original_training_loop='vta_cf_ablation.Experiment.run',original_objective='vta_cf_ablation.Experiment.objectives',
        new_archive_checkpoints='1000, 2000 and 3000 retained plus step zero initialization'))
    db.close()


class Pure265(robot.RobotExperiment):
    def __init__(self,root,phase,arm):
        assert (phase,arm)==('multi','B1')
        super().__init__(root,phase,arm)
        manifest=read(root/'manifest.json')
        self.panel=manifest['train_probe']
        self.by_ids={tuple(p['ids']):'train' for p in self.train}
        self.by_ids.update({tuple(p['ids']):'val' for p in self.val})
        self.steps=3000
        self.cksteps={0,*CHECKPOINTS}
        # Identical ordered draws and gradient accumulation scheme as the 32-pair arm.
        g=np.random.default_rng(7331)
        self.order=np.concatenate([g.permutation(len(self.train)) for _ in range((self.steps*self.accum)//len(self.train)+1)])
        self.encoded={}

    @torch.no_grad()
    def encode(self,views):
        pipe=self.rt.pipeline
        pack=pipe.canonicalize({n:torch.from_numpy(views[k]) for n,k in zip(self.rt.config.data.camera_names,VIEWS,strict=True)})
        z=self.rt.pipeline.visual_tower.frontend.reference_assets.encode_video(pack.video.to(self.dev),
              placements=pack.placements,reset_cache=True).detach().clone()
        assert z.shape==(1,48,5,8,16)
        return z

    def inputs(self,item):
        ids=tuple(item['ids'])
        if ids in self.cache:
            return self.cache[ids]
        split=self.by_ids[ids]
        task=item['task']
        assert item['context'] in self.db.splits[split]['contexts'] and all(ep in self.db.splits[split]['samples'] for ep in ids)
        clips=[self.db.clip('cf',task,ep,0) for ep in ids]
        assert all(np.array_equal(clips[0][2][k][0],clips[1][2][k][0]) for k in VIEWS)
        samples=[]
        for ep,(q,_,views) in zip(ids,clips,strict=True):
            if ep not in self.encoded:
                self.encoded[ep]=(torch.load(MIXED/f'cf_latents/{ep}.pt',map_location=self.dev,weights_only=True)
                                  if split=='train' else self.encode(views))
            z=self.encoded[ep]
            assert z.shape==(1,48,5,8,16)
            samples.append((z,torch.from_numpy(q[0]).to(self.dev),self.db.uv(task,q[:,:3])))
        assert torch.equal(samples[0][0][:,:,:1],samples[1][0][:,:,:1]) and torch.equal(samples[0][1],samples[1][1])
        weights=torch.from_numpy(motion([c[2] for c in clips])[0]).to(self.dev)
        self.cache[ids]=clips,samples,weights
        return self.cache[ids]

    def audit(self,samples):
        super().audit(samples)
        target=self.out/'latent_parity.json'
        if target.exists():
            return
        checks=[]
        for pair in [next(p for p in self.train if p['task']==task) for task in range(10)]:
            clips,cached,_=self.inputs(pair)
            for ep,(_,_,views),(z,_,_) in zip(pair['ids'],clips,cached,strict=True):
                fresh=self.encode(views)
                assert torch.equal(z,fresh),(pair['task'],ep,float((z-fresh).abs().max()))
                checks.append(dict(task=pair['task'],episode=ep,max_abs=0.))
        save(target,dict(reference_cache=str(MIXED/'cf_latents'),fresh_producer_encoding=checks,
            pair_cache_key='both CF sample IDs, independent of shared context key',
            original_checkpoints_used_for_training=False))

    def evaluation(self,step):
        if step not in CHECKPOINTS:
            return
        for split,pairs in [('val',self.val),('train',self.panel)]:
            for pair in pairs:
                self.evaluate_one(pair,step,173,split,(73000,73001))
        print('PRIMARY_EVAL',step,flush=True)

    def closed(self):
        # The common live simulator harness runs the matched deadline in post-evaluation.
        metrics={step:[read(f) for f in sorted((self.out/f'eval_{step:04d}/seed173/val').glob('*/metrics.json'))] for step in CHECKPOINTS}
        assert all(len(v)==6 for v in metrics.values())
        best=max(metrics,key=lambda s:(sum(r['follow'] for r in metrics[s]),float(np.median([r['response'] for r in metrics[s]])),-s))
        target=self.root/'train_done.json'
        if not target.exists():
            save(target,dict(best=best,final=3000,selected=sorted({2000,3000,best}),
                ranking='Val CFG1 seed 173 following count, median signed movement response, earlier step'))
        print('TRAIN_SELECTED',best,flush=True)


def post(job,phase,value):
    steps=read(job.root/'train_done.json')['selected']
    for step in steps:
        path=job.out/f'checkpoint_{step:04d}.pt'
        archive=torch.load(path,map_location=job.dev,weights_only=True)
        assert archive['step']==step
        job.mod.load_state_dict(archive['injector'])
        job.lora.load_state_dict(archive['video_qv'])
        del archive
        if phase=='seed':
            if not hasattr(job,'pure_seed'):
                job.audit(job.inputs(job.train[0])[1])
            for pair in job.val:
                job.evaluate_one(pair,step,value,'val',())
        else:
            closed(job,step,1.,value)
    job.db.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('stage',choices=['setup','train','seed','closed'])
    ap.add_argument('--value',type=int)
    ar=ap.parse_args()
    if ar.stage=='setup':
        setup(ar.root)
    else:
        if ar.stage=='seed':
            assert ar.value in (271,409)
        if ar.stage=='closed':
            assert ar.value in (14,22,43)
        original=Experiment.run if ar.stage=='train' else lambda self:post(self,ar.stage,ar.value)
        with patch.object(robot,'RobotExperiment',Pure265),patch.object(Pure265,'run',original):
            robot.run(ar.root,'multi','B1')
