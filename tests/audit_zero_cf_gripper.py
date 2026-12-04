"""Count real training draws and all eligible windows using recorded actions and poses only."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

import h5py
import numpy as np

ROOT = Path("/ML-vePFS/novel_rd/jesse")
DATA = ROOT / "dataset/LIBERO-CF64k"
BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "zero_diagnosis/cf"
H = 16
# These seven tasks only require picking up named free objects. Tasks 0–2 also
# require interactions with articulated fixtures and are excluded here.
PICKUPS = {3:("moka_pot_1","moka_pot_2"),4:("alphabet_soup_1","cream_cheese_1"),
    5:("alphabet_soup_1","tomato_sauce_1"),6:("cream_cheese_1","butter_1"),
    7:("porcelain_mug_1","white_yellow_mug_1"),8:("porcelain_mug_1","chocolate_pudding_1"),
    9:("black_book_1",)}


def read(path):
    return json.loads(path.read_text())


def pickup_qpos(group, task):
    root = ET.fromstring(group.attrs["model_file"])
    offset = 1  # flattened MuJoCo state starts with the time
    addresses={}
    for j in root.find("worldbody").iter():
        if j.tag not in ("joint", "freejoint"):
            continue
        name=j.get("name","").removesuffix("_joint0")
        if name in PICKUPS[task]:
            assert j.get("type")=="free"
            addresses[name]=offset
        offset += {"free": 7, "ball": 4}.get(j.get("type"), 1)
    assert set(addresses)==set(PICKUPS[task])
    return [addresses[name] for name in PICKUPS[task]]


def windows(mask):
    cumulative = np.r_[0, np.cumsum(mask, dtype=np.int64)]
    return cumulative[H:] - cumulative[:-H]


def stats(closed, index, parent, pos, book, is_cf):
    first = np.flatnonzero(parent["closed"])
    before = index < first[0] if len(first) else np.zeros(len(index), dtype=bool)
    # Parent actions use raw HDF action indices. The recorded eef observation
    # immediately before its first close is at the preceding observation index.
    ref = parent["pos"][max(0, first[0]-1)] if len(first) else np.full(3, np.nan)
    d = np.linalg.norm(pos-ref, axis=1)
    parent_inbounds = index < len(parent["closed"])
    matched = parent["closed"][index.clip(max=len(parent["closed"])-1)]
    wclose = windows(closed)
    one = np.ones(len(wclose), dtype=np.int64)
    features = {"windows":one, "any_close":wclose>0, "closed_steps":wclose,
                "clip_t0":np.arange(len(wclose))==0,
                "clip_t0_with_close":(np.arange(len(wclose))==0)&(wclose>0),
                "first16_parent_starts":index[:len(wclose)]<16,
                "first16_parent_starts_with_close":(index[:len(wclose)]<16)&(wclose>0),
                "wholly_before_parent_first_close":windows(before)==H,
                "wholly_before_parent_first_close_with_close":(windows(before)==H)&(wclose>0),
                "aligned_16":windows(parent_inbounds)==H,
                "parent_open_16":windows(parent_inbounds & ~matched)==H,
                "parent_open_16_with_close":(windows(parent_inbounds & ~matched)==H)&(wclose>0),
                "any_close_matching_parent_open":windows(closed & parent_inbounds & ~matched)>0,
                "before_parent_first_with_close":windows(before & closed)>0}
    starts=index[:len(wclose)]
    early_quarter=starts<len(parent["closed"])/4
    features["first_quarter_parent_starts"]=early_quarter
    features["first_quarter_parent_starts_with_close"]=early_quarter&(wclose>0)
    onset=np.r_[False, (~closed[:-1]) & closed[1:]]
    features["any_new_close"]=windows(onset)>0
    features["new_close_before_parent_first"]=windows(before&onset)>0
    for cm in (15,20,25):
        far = before & (d>cm/100)
        features[f"early_far{cm}"] = windows(far)>0
        features[f"early_far{cm}_with_close"] = windows(far&closed)>0
    if book is not None:
        distances = np.linalg.norm(pos-book, axis=1)
        for cm in (15,20,25):
            # CF clips contain the object's absolute position at frame 0 only.
            # End the stationary-target proxy on first approach inside this radius.
            far = distances>cm/100
            if is_cf:
                far = np.logical_and.accumulate(far)
            features[f"book_far{cm}"] = windows(far)>0
            features[f"book_far{cm}_with_close"] = windows(far&closed)>0
            features[f"book_far{cm}_with_new_close"] = windows(far&onset)>0
        # Direct geometry, all expert states, and ONLY the recorded frame 0 of each CF.
        if is_cf:
            at0 = np.arange(len(wclose))==0
            features["book_exact_start_far20"] = at0 & (distances[0]>.2)
            features["book_exact_start_far20_immediate_close"] = features["book_exact_start_far20"] & closed[0]
        else:
            features["book_exact_start_far20"] = distances[:len(wclose)]>.2
            features["book_exact_start_far20_immediate_close"] = features["book_exact_start_far20"] & closed[:len(wclose)]
    return features


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    split = read(BASE/"split.json")
    tr = split["splits"]["train"]
    schedules = {}
    for run in ("ft_v2","ft_v3"):
        h = read(BASE/run/"history.json")
        updates = read(BASE/run/"schedule.json")["updates"]
        assert h["status"]=="complete"
        for label,n in ((run,len(h["updates"])),(run+"_selected_exposure",h["best_step"])):
            assert n <= len(updates)
            plan = defaultdict(list)
            for batch in updates[:n]:
                for w in batch:
                    plan[(w["source"],w["task"],w["episode"])].append(w["start"])
            schedules[label] = plan
    # Every addition here is train-only.
    experts = {}
    tasks = read(DATA/"dataset.json")["tasks"]
    for t in tasks:
        tid=t["task_id"]
        f,=(ROOT/"dataset/libero_10").glob("*_"+t["prompt"].replace(" ","_")+"_demo.hdf5")
        with h5py.File(f,"r") as h:
            for task,ep in tr["experts"]:
                if task!=tid:
                    continue
                g=h[f"data/demo_{ep}"]
                xa=g["actions"][:]
                addrs=pickup_qpos(g,task) if task in PICKUPS else []
                pickup_positions=np.stack([g["states"][:,a:a+3] for a in addrs],axis=1) if addrs else None
                if task==9:
                    assert addrs==[10]
                experts[task,ep]=dict(closed=xa[:,6]>0,pos=g["obs/ee_pos"][:],arm=xa[:,:6],
                    pickup_addrs=addrs,pickups=pickup_positions,
                    book=pickup_positions[:,0,:] if task==9 else None)
    totals=defaultdict(Counter)
    kinds=defaultdict(Counter)
    def collect(key,features,kind):
        source,task,_=key
        for run,plan in [("all_train_sliding",None),*schedules.items()]:
            idx=slice(None) if plan is None else np.asarray(plan.get(key,()),dtype=int)
            vals={name:int(value[idx].sum()) for name,value in features.items()}
            for cohort in ("all_tasks",f"task_{task}"):
                totals[run,source,cohort].update(vals)
            if kind is not None:
                kinds[run,kind].update({k:vals[k] for k in ("windows","parent_open_16_with_close","early_far20_with_close")})
    for (task,ep),a in experts.items():
        n=len(a["closed"])-1
        f=stats(a["closed"][1:],np.arange(1,n+1),a,a["pos"][:n],a["book"][:n] if task==9 else None, False)
        if task in PICKUPS:
            distance=np.linalg.norm(a["pickups"][:n]-a["pos"][:n,None,:],axis=2).min(axis=1)[:n-H+1]
            far=distance>.2
            f["exact_pickups_observed"]=np.ones_like(far,dtype=int)
            f["exact_pickups_far20"]=far
            f["exact_pickups_far20_close_now"]=far&a["closed"][1:1+len(far)]
        collect(("real_demo",task,ep),f,None)
    contexts={r["context_id"]:r for r in map(json.loads,(DATA/"contexts.jsonl").read_text().splitlines())}
    samples={r["sample_id"]:r for r in map(json.loads,(DATA/"samples.jsonl").read_text().splitlines())}
    groups=defaultdict(list)
    for ep in tr["samples"]:
        row=samples[ep]
        groups[row["shard"]].append(row)
    need_ctx={r["context_id"] for rs in groups.values() for r in rs}
    states={}
    for f in sorted((DATA/"shards").glob("contexts-*.tar")):
        with tarfile.open(f,"r:") as a:
            for m in a:
                cid=int(Path(m.name).stem)
                if cid in need_ctx:
                    with np.load(a.extractfile(m)) as z:
                        states[cid]=z["simulator_state"]
    assert set(states)==need_ctx
    match_unchanged=Counter()
    for shard,rs in groups.items():
        with tarfile.open(DATA/shard,"r:") as a:
            for r in rs:
                cid=r["context_id"]
                parent=split["parents"][str(contexts[cid]["parent_id"])]
                assert parent["split"]=="train" and parent["task"]==r["task_id"]
                expert=experts[parent["task"],parent["demo"]]
                with np.load(a.extractfile(r["path"])) as z:
                    action=z["future_actions"]
                    closed=action[:,6]>0
                    pos=z["observation.state"][:-1,:3]
                start=int(round(states[cid][0]*20))
                index=start+np.arange(len(closed))
                t=r["task_id"]
                feat=stats(closed,index,expert,pos,states[cid][10:13] if t==9 else None,True)
                same_arm=np.zeros(len(closed),dtype=bool)
                n=min(len(action),max(0,len(expert["arm"])-start))
                same_arm[:n]=np.all(np.abs(action[:n,:6]-expert["arm"][start:start+n])<=1e-6,axis=1)
                feat["parent_open_16_with_close_same_arm_16"]=(windows(same_arm)==H)&feat["parent_open_16_with_close"]
                if t in PICKUPS:
                    at0=feat["clip_t0"]
                    distance=min(np.linalg.norm(pos[0]-states[cid][a:a+3]) for a in expert["pickup_addrs"])
                    far=at0&(distance>.2)
                    feat["exact_pickups_observed"]=at0
                    feat["exact_pickups_far20"]=far
                    feat["exact_pickups_far20_close_now"]=far&closed[0]
                    inparent=start<len(expert["closed"])
                    feat["exact_pickups_far20_parent_recorded"]=far&inparent
                    parent_open=inparent and not expert["closed"][start]
                    feat["exact_pickups_far20_parent_open"]=far&parent_open
                    feat["exact_pickups_far20_parent_open_close_now"]=far&parent_open&closed[0]
                    # Hold task, parent and action clock fixed, and require both
                    # recorded scenes to satisfy the same object-distance rule.
                    paired_far=np.zeros_like(far)
                    parent_closed=False
                    if 0<start<len(expert["closed"]):
                        before_pos=expert["pos"][start-1]
                        parent_distance=np.linalg.norm(expert["pickups"][start-1]-before_pos,axis=1).min()
                        paired_far=far&(parent_distance>.2)
                        parent_closed=expert["closed"][start]
                    feat["paired_exact_both_far20"]=paired_far
                    feat["paired_exact_both_far20_cf_close"]=paired_far&closed[0]
                    feat["paired_exact_both_far20_expert_close"]=paired_far&parent_closed
                    feat["paired_exact_both_far20_cf_close_expert_open"]=paired_far&closed[0]&~np.bool_(parent_closed)
                collect(("counterfactual_dynamics",t,r["sample_id"]),feat,r["perturbation"])
                if r["perturbation"].startswith("gripper_") or r["perturbation"]=="invert_gripper":
                    if n:
                        eq=np.all(np.abs(action[:n,:6]-expert["arm"][start:start+n])<1e-6,axis=1)
                        match_unchanged.update(matched_arm_steps=int(eq.sum()),eligible_steps=n,clips=1)
        print("done",shard,flush=True)
    out={"counts":{"/".join(k):dict(v) for k,v in totals.items()},
         "perturbation_breakdown":{"/".join(k):dict(v) for k,v in kinds.items()},
         "parent_clock_arm_alignment_control":dict(match_unchanged),
         "notes":["All Train sliding = all contiguous 16-control windows, stride 1, including closed and padded CF tails.",
         "Actual draws include duplicates. Selected exposure is each run's own updates up to its chosen checkpoint; v3 additionally inherits v2 selected exposure.",
         "CF indices use rounded 20 Hz boundary simulation time plus local t. Compare against raw parent action at this index. Expert windows start at raw action j+1.",
         "Parent_open_16 windows require all sixteen aligned parent actions recorded open, without padded parent labels.",
         "early_far20_with_close counts windows with at least one closed command before first recorded parent close, with actual end-effector >20 cm from its parent's EEF immediately before that close. This is a spatial proxy, not a measured contact label.",
         "Task 9 only: expert book coordinates from time-matched native free-joint position, CF book coordinates from initial simulator state and stopped on first entry within the radius. Only CF t=0 has direct geometry; later CF geometry is a stationary-book proxy. The distance is EE-to-book-center, not closest-body distance.",
         "exact_pickups uses tasks 3–9, nearest named pickup-object free-joint center. Excludes fixture-manipulation tasks 0–2. CF exact counts use clip boundaries alone; expert exact counts use every window start with contemporaneous native state. These are different observation-time distributions.",
         "No simulation, inference, training, or weights opened."]}
    (OUT/"counts.json").write_text(json.dumps(out,indent=2)+"\n")
    for key,row in totals.items():
        if key[-1]=="all_tasks":
            print(key,{k:row[k] for k in ("windows","any_close","parent_open_16","parent_open_16_with_close","early_far20","early_far20_with_close")})
    print("parent check",dict(match_unchanged))

if __name__=="__main__":
    main()
