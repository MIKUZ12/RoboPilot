"""Locked data, camera projection and paired interventions for trajectory-conditioned VTA."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from idm_book_data import ROOT, VIEWS, write_json

sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import LiberoWindows

OUT=ROOT/"experiments/vta-eef-trajectory"
SPLIT=ROOT/"experiments/idm-asymmetric-r1/split.json"
VAL_BOOK=(14,22,43)


def cos(a,b):
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))


class Tracks(LiberoWindows):
    def __init__(self):
        super().__init__(ROOT/"dataset",SPLIT)
        self.camera={}
        for task,path in self.paths.items():
            demo=next(d for k,d in self.splits["train"]["experts"] if k==task)
            with h5py.File(path) as f:
                root=ET.fromstring(f[f"data/demo_{demo}"].attrs["model_file"])
            cam=root.find('./worldbody/camera[@name="agentview"]')
            assert cam is not None
            pos=np.fromstring(cam.get("pos"),sep=" ")
            quat=np.fromstring(cam.get("quat"),sep=" ")
            axes=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()*[1,-1,-1]
            focal=64/np.tan(np.deg2rad(float(cam.get("fovy",45)))/2)
            self.camera[task]=pos,axes,focal

    def uv(self,task,xyz):
        pos,axes,focal=self.camera[task]
        xyz=(xyz-pos)@axes
        assert (xyz[...,2]>0).all()
        return 63.5+focal*xyz[...,:2]/xyz[...,2:]

    def clip(self,source,task,episode,t,span=16,images=True):
        if source=="cf":
            assert self.samples[episode]["task_id"]==task
            with self.sample_member(episode) as f,np.load(f,allow_pickle=False) as a:
                q=a["observation.state"][t:t+span+1]
                actions=a["future_actions"][t:t+span]
                views={k:a["observation.images."+k][t:t+span+1].copy() for k in VIEWS} if images else {}
        else:
            with h5py.File(self.paths[task]) as f:
                g=f[f"data/demo_{episode}"];o=g["obs"];s=slice(t,t+span+1)
                q=np.column_stack([o[k][s] for k in ("ee_pos","ee_ori","gripper_states")])
                actions=g["actions"][t+1:t+span+1]
                views={k:np.ascontiguousarray(o[k][s][:,::-1]) for k in VIEWS} if images else {}
        assert q.shape==(span+1,8) and actions.shape==(span,7)
        return q.astype(np.float32),actions.astype(np.float32),views

    def train_case(self,slot,stage):
        # Exactly three CF and two expert per five slots. Each rank alternates sources.
        rng=np.random.default_rng([731,stage,slot])
        source=("cf","expert","cf","expert","cf")[slot%5]
        if source=="cf":
            ep=int(rng.choice(self.splits["train"]["samples"]));task=self.samples[ep]["task_id"];length=129
        else:
            task,ep=self.splits["train"]["experts"][int(rng.integers(len(self.splits["train"]["experts"])))]
            length=self.expert_length(task,ep)
        # Include fork onsets and sample single-block and history-conditioned examples.
        start=0 if rng.random()<0.20 else int(rng.integers(length-16))
        history=16 if start>=16 and rng.random()<0.5 else 0
        return source,task,ep,start,history,bool(rng.random()<0.1)


def lock():
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/"panel.json"
    if file.exists():
        return
    db=Tracks();val=db.splits["val"]
    assert all([9,d] in val["experts"] for d in VAL_BOOK)
    assert (len(db.splits["train"]["experts"]),len(db.splits["train"]["samples"]))==(442,3436)
    for k in ("experts","parents","contexts","samples"):
        sets=[{tuple(x) if isinstance(x,list) else x for x in db.splits[s][k]} for s in ("train","val","test")]
        assert not any(a&b for a,b in combinations(sets,2))
    by=defaultdict(list)
    for ep in val["samples"]:
        r=db.samples[ep];by[r["context_id"]].append(ep)
    candidates=[]
    for ctx,ids in by.items():
        if len(ids)<2:continue
        task=db.samples[ids[0]]["task_id"]
        branches={}
        for ep in ids:
            q,a,_=db.clip("cf",task,ep,0,images=False)
            uv=db.uv(task,q[:,:3])
            branches[ep]=q,uv,a[:,:3].sum(0)
        for i,j in combinations(ids,2):
            qa,ua,aa=branches[i];qb,ub,ab=branches[j]
            assert np.max(abs(qa[0]-qb[0]))<1e-4
            va=ua[-1]-ua[0];vb=ub[-1]-ub[0]
            div=float(np.linalg.norm(va-vb));angle=cos(va,vb)
            if min(np.linalg.norm(aa),np.linalg.norm(ab))<0.5:continue
            if min(np.linalg.norm(va),np.linalg.norm(vb))<2 or div<5 or angle>.45 or cos(aa,ab)>.5:continue
            if not ((np.stack([ua,ub])>=1)&(np.stack([ua,ub])<=126)).all():continue
            candidates.append(dict(task=task,context=ctx,ids=[i,j],separation_px=div,cos_2d=angle,cos_actions=cos(aa,ab)))
    pairs=[]
    for item in sorted(candidates,key=lambda x:(x["task"]!=9,-x["separation_px"])):
        if item["task"] in [p["task"] for p in pairs]:continue
        views=[db.clip("cf",item["task"],ep,0)[2] for ep in item["ids"]]
        if any(not np.array_equal(views[0][k][0],views[1][k][0]) for k in VIEWS):continue
        pairs.append(item)
        if len(pairs)==6:break
    assert len(pairs)>=4,pairs
    write_json("panel.json",dict(pairs=pairs,book=list(VAL_BOOK),seed=173,sigma=.875,
        gate=">=75% of pairs: delta-action cosine >=0.5, projected response >=0.25 and both branches select their own direction; >=75% positive GT-aligned image response in each view with >=0.5/255 difference in its ROI; all 3 expert-trajectory rollouts grasp and place",
        selection="Distinct tasks, same context and identical two current images, first 16 controls, ranked by GT endpoint separation only",
        scale_trigger=">=half pairs have delta-action cosine >=0.5 and response >=0.05 at scale 1",
        cks="choose by number of following pairs, image agreement, then median action response capped at 1; checkpoint or scale comparisons restricted to Val"),OUT)
    print(json.dumps(pairs),flush=True)
    db.close()


if __name__=="__main__":
    lock()
