"""Cross-check the paired CF intervention against the on-disk Train trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np

from check_asymmetric_v2_schedule import main as verify_source_and_strata

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import LiberoWindows, write_result


def read(path):
    return json.loads(path.read_text())


def verify(out):
    base=out.parent
    verify_source_and_strata(out)
    data=LiberoWindows(ROOT/"dataset",base/"split.json")
    split=read(base/"split.json")
    contexts={x["context_id"]:x for x in map(json.loads,(data.cf/"contexts.jsonl").read_text().splitlines())}
    archives={}
    clocks={}
    parents={}
    sequences={}
    kcounts=Counter()
    by_task=Counter()
    by_perturbation=Counter()
    def cf_status(w):
        sample=data.samples[w["episode"]]
        ctx=contexts[sample["context_id"]]
        parent=split["parents"][str(ctx["parent_id"])]
        assert parent["split"]=="train" and parent["task"]==w["task"]
        ep=(w["task"], parent["demo"])
        if ep not in parents:
            with h5py.File(data.paths[ep[0]],"r") as f:
                parents[ep]=f[f"data/demo_{ep[1]}/actions"][:]
        cid=sample["context_id"]
        if cid not in clocks:
            shard=ctx["shard"]
            if shard not in archives:
                archives[shard]=tarfile.open(data.cf/shard,"r:")
            with np.load(archives[shard].extractfile(ctx["path"])) as z:
                clocks[cid]=int(np.rint(z["simulator_state"][0]/.05))
        start=w["start"]
        i=clocks[cid]+start
        if w["episode"] not in sequences:
            sequences[w["episode"]]=data.action_sequence(w["source"],w["task"],w["episode"])
        label=sequences[w["episode"]][start:start+16]
        parent_block=parents[ep][i:i+16]
        valid=len(parent_block)==16
        rejected=bool(valid and max(parent_block[:,6])<0 and max(label[:,6])>0)
        arm_matched=bool(valid and np.allclose(parent_block[:,:6],label[:,:6],atol=1e-6,rtol=0))
        return valid,rejected,arm_matched,sample["perturbation"],i
    try:
        schedule=read(out/"schedule.json")["updates"]
        baseline=read(base/"ft_v2/schedule.json")["updates"][:len(schedule)]
        ledger=read(out/"replacement_ledger.json")["replacements"]
        changes={(r["update"],r["slot"]):r for r in ledger}
        assert len(ledger)==len(changes)
        for step,(old_batch,new_batch) in enumerate(zip(baseline,schedule,strict=True),1):
            for slot,(old,new) in enumerate(zip(old_batch,new_batch,strict=True)):
                assert all(old[k]==new[k] for k in ("source","task","stratum"))
                delta=changes.get((step,slot))
                assert (old!=new)==bool(delta)
                if delta:
                    assert delta["original"]==old and delta["replacement"]==new
                    kcounts[delta["reason"]]+=1
                if new["source"]=="real_demo":
                    if delta:
                        assert delta["reason"]=="early_open_floor" and 0<=new["start"]<=15
                    continue
                valid_old,rejected,arm,kind,_=cf_status(old)
                valid_new,rejected_new,_,_,new_clock=cf_status(new)
                assert not rejected_new
                if rejected:
                    assert delta and delta["reason"]=="parent_open_cf_close"
                    by_perturbation[kind]+=1
                    by_task[old["task"]]+=1
                    kcounts["original_cf_conflicts"]+=1
                    kcounts["filtered_same_six_axes"]+=int(arm)
                    assert delta["original_six_arm_axes_equal"]==arm
                if delta:
                    assert valid_new
                    if delta["reason"]=="early_open_floor":
                        assert 0<=new_clock<=15 and new["stratum"]=="open"
                if not valid_new:
                    assert old==new and not valid_old
                    kcounts["untouched_unknown_parent_tail"]+=1
        assert kcounts["original_cf_conflicts"]==kcounts["parent_open_cf_close"]
        assert len(changes)==sum(v for k,v in kcounts.items() if k in ("parent_open_cf_close","early_open_floor"))
        audit=read(out/"initial_exposure.json")
        assert bool(kcounts["early_open_floor"])==audit["floor_enabled"]
        if audit["floor_enabled"]:
            for source in ("real_demo","counterfactual_dynamics"):
                count=read(out/"sampling_intervention.json")["v4"][source+"/parent"]
                assert count["early_eligible_open"]>=.25*count["eligible_open"]
        write_result(out/"sampling_verified.json",dict(status="pass",windows_verified=10*len(schedule),
                     counters=dict(kcounts),removed_by_task=by_task,removed_by_perturbation=by_perturbation))
        print("PASS Option A",dict(kcounts),flush=True)
    finally:
        data.close()
        for f in archives.values(): f.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    verify(parser.parse_args().run)
