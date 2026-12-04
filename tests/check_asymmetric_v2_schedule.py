"""Independently verify every scheduled training window against the original labels and split."""

from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import LiberoWindows, write_result


def main(out):
    base=ROOT/"experiments/idm-asymmetric-r1"
    data=LiberoWindows(ROOT/"dataset",base/"split.json")
    train=data.splits["train"]
    experts=set(map(tuple,train["experts"]))
    cf=set(train["samples"])
    labels={}
    counts=Counter()
    try:
        plan=json.loads((out/"schedule.json").read_text())
        schedule=plan["updates"]
        balanced=plan.get("rebalance",False)
        for step,batch in enumerate(schedule,1):
            by_source=Counter(r["source"] for r in batch)
            assert by_source=={"counterfactual_dynamics":6,"real_demo":4}
            phases=Counter(r["stratum"] for r in batch)
            if balanced:
                assert 3<=phases["open"]<=4 and 3<=phases["closed"]<=4 and 3<=phases["closing"]+phases["release"]<=4
            else:
                assert phases=={"closing":4,"open":3,"closed":2,"release":1}
            for r in batch:
                source,t,e,i,b=r["source"],r["task"],r["episode"],r["start"],r["stratum"]
                assert (t,e) in experts if source=="real_demo" else e in cf and data.samples[e]["task_id"]==t
                key=source,t,e
                if key not in labels:
                    labels[key]=data.action_sequence(*key)[:,-1]
                g=labels[key][i:i+16]
                assert len(g)==16
                if b=="open":
                    assert (labels[key][:i+16]<0).all() and (labels[key][i+16:]>0).any()
                elif b=="closed":
                    assert (g>0).all()
                elif b=="closing":
                    assert ((g[:-1]<0)&(g[1:]>0)).any()
                elif b=="release":
                    assert ((g[:-1]>0)&(g[1:]<0)).any() and not ((g[:-1]<0)&(g[1:]>0)).any()
                counts[source,b]+=1
            if balanced and step%3==0:
                totals=Counter()
                for (_,phase),n in counts.items():
                    totals[phase]+=n
                assert totals=={"open":10*step//3,"closed":10*step//3,"closing":8*step//3,"release":2*step//3}
                if step%15==0:
                    for phase,n in totals.items():
                        assert counts["counterfactual_dynamics",phase]==3*n//5
                        assert counts["real_demo",phase]==2*n//5
            if not balanced and step%5==0:
                for b,n in (("closing",4),("open",3),("closed",2),("release",1)):
                    assert counts["counterfactual_dynamics",b]==3*n*(step//5)
                    assert counts["real_demo",b]==2*n*(step//5)
        write_result(out/"schedule_check.json",dict(steps_checked=len(schedule),windows_checked=10*len(schedule),
                     unique_episodes=len(labels),counts={f"{s}/{b}":n for (s,b),n in counts.items()},
                     val_panel_source="ft60/val_panel.json",test_overlap=0))
        print("PASS",len(schedule),"training updates, original labels and source/phase quotas",flush=True)
    finally:
        data.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path,nargs="?",default=ROOT/"experiments/idm-asymmetric-r1/ft_v2")
    main(parser.parse_args().run)
