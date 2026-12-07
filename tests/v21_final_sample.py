"""Replayable V2.1 candidate allocation with physical and Episode/Fork dedup."""
import argparse
from collections import Counter,defaultdict
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import random

import numpy as np

from v21_inherit_intent_index import ENDPOINT_TAIL_STATUS, connect

SHORT_WINDOW_STATUS = ("isolated_existing_tail", ENDPOINT_TAIL_STATUS)
TAIL_SLOTS = (12,8,4,12,8,4,12,8)


def batch_slots(world, short, replay_quota=4, *, step=0, replay_routes=False):
    if world!=8 or replay_quota not in (2,4):
        raise ValueError("V2.1 candidate plans use 8 ranks and 2 or 4 Replay slots")
    slots=[]
    stride=world//replay_quota
    for rank in range(world):
        tail=TAIL_SLOTS[(rank+(step//16 if replay_routes else 0))%world] if short else 16
        items=[("expert",16,"SUBTASK"),("cf",16,"PATH"),("expert",tail,"PATH")]
        offset=(rank-step)%world if replay_routes else rank
        if offset%stride==0:
            phase=(step//8+offset//stride)%4 if replay_routes else 0
            if short and phase & 2:
                if phase & 1:
                    items[0]=("expert",16,"PATH")
                items[2]=("reverse",tail,"SUBTASK" if phase & 1 else "PATH")
            elif phase & 1:
                items[0]=("reverse",16,"SUBTASK")
            else:
                items.append(("reverse",16,"PATH"))
        items.extend([("expert",16,"PATH")]*(8-len(items)))
        slots.extend((rank,*item) for item in items)
    return slots


class Schedule:
    def __init__(self,index):
        self.episodes={}
        self.groups=defaultdict(lambda:defaultdict(list))
        self.times=defaultdict(lambda:defaultdict(set))
        self.light=set()
        with connect(index) as db:
            for rid,key,src,fork,raw in db.execute("SELECT id,physical_episode_id,source,fork,record FROM episode"):
                parent=json.loads(raw).get("parent_physical_episode_id",key)
                self.episodes[rid]=dict(key=key,source=src,fork=fork,parent=parent)
            for oid, in db.execute("SELECT operation_id FROM path_variant WHERE variant='light_1_2px'"):
                self.light.add(oid)
            for w in db.execute("""SELECT w.episode_id,w.start,w.stop,w.length,w.status,o.id,o.mode,o.pool,o.start,o.end,
                                   o.path_valid,o.subtask_valid,e.source
                                   FROM window_span w JOIN operation o ON o.id=w.operation_id
                                   JOIN episode e ON e.id=w.episode_id WHERE o.mode_valid"""):
                rid,s,e,n,status,oid,mode,pool,os,oe,path,text,source=w
                if n==16 and status!="ready" or n<16 and status not in SHORT_WINDOW_STATUS:
                    continue
                granularity="local" if pool in ("D1","D2","D3","D4","D5","reverse_local",
                                                "visual_fixture_rotate","fixture_detach_candidate","fixture_text") else "complete"
                for route,valid in (("PATH",path),("SUBTASK",text)):
                    if not valid:
                        continue
                    cat=(source,n,route)
                    self.groups[cat][rid].append((s,e,oid,mode,pool,granularity,oe-os))
                    self.times[cat][rid].update(range(s,e))
        self.choices={cat:tuple(book) for cat,book in self.times.items()}
        self.times={cat:{rid:tuple(sorted(ts)) for rid,ts in book.items()} for cat,book in self.times.items()}

    @lru_cache(maxsize=32768)
    def condition_options(self,category,episode,t):
        options=defaultdict(list)
        for start,stop,*fields in self.groups[category][episode]:
            if start<=t<stop:
                options[fields[3]].append(tuple(fields))
        return tuple(options.values())

    def draw(self,rng,world,short,*,replay_quota=4,step=0,replay_routes=False):
        slots=batch_slots(world,short,replay_quota,step=step,replay_routes=replay_routes)
        return self.draw_slots(rng,slots)

    def draw_slots(self,rng,slots):
        taken_parent,taken_forks=set(),set()
        result=[]
        # Select restricted pools first so feasibility does not depend on prior broad expert draws.
        order=sorted(range(len(slots)),key=lambda i:len(self.choices[slots[i][1:]]))
        for i in order:
            rank,src,n,route=slots[i];category=src,n,route
            candidates=self.choices[category]
            def allowed(r):
                e=self.episodes[r]
                return e["parent"] not in taken_parent and (src!="cf" or e["fork"] not in taken_forks)
            for _ in range(80):
                r=rng.choice(candidates)
                if allowed(r):
                    break
            else:
                legal=[r for r in candidates if allowed(r)]
                if not legal:
                    raise ValueError(f"infeasible no-repeat allocation {category}")
                r=rng.choice(legal)
            episode=self.episodes[r]
            taken_parent.add(episode["parent"])
            if src=="cf":
                taken_forks.add(episode["fork"])
            t=rng.choice(self.times[category][r])
            options=self.condition_options(category,r,t)
            oid,mode,pool,granularity,motion_length=rng.choice(rng.choice(options))
            variant="light_1_2px" if route=="PATH" and src=="expert" and oid in self.light and rng.random()<.15 else "raw"
            result.append(dict(rank=rank,source=src,route=route,length=n,row=r,t=t,operation=oid,mode=mode,pool=pool,
                               granularity=granularity,operation_steps=motion_length,variant=variant))
        assert len(taken_parent)==len(result)==len(slots)
        assert len(taken_forks)==sum(src=="cf" for _,src,_,_ in slots)
        return sorted(result,key=lambda x:x["rank"])


def quant(values,universe):
    a=np.array(list(values.values()),dtype=int)
    return dict(observed=len(a),eligible=universe,zero=universe-len(a),
                zero_rate=(universe-len(a))/universe if universe else 0,
                nonzero_p50=float(np.percentile(a,50)) if len(a) else 0,
                nonzero_p95=float(np.percentile(a,95)) if len(a) else 0,
                max=int(a.max()) if len(a) else 0,
                repeats=int(a.sum()-len(a)))


def simulate(schedule,out,steps,short,*,replay_quota=4,replay_routes=False):
    recipe="mixed" if short else "full_control"
    mode=f"{recipe}_{56-replay_quota}_8_{replay_quota}" if replay_routes else recipe
    rng=random.Random(173)
    physical=defaultdict(Counter);episodes=defaultdict(Counter);forks=set()
    stats=Counter()
    cat={slot[1:] for step in range(128) for slot in batch_slots(8,short,replay_quota,step=step,replay_routes=replay_routes)}
    universe=defaultdict(set); universe_episode=defaultdict(set)
    for source,n,route in cat:
        for r,times in schedule.times[source,n,route].items():
            universe[source].update((r,t,n) for t in times)
            universe_episode[source].add(schedule.episodes[r]["parent"])
    with gzip.open(out/f"sampling_{mode}.csv.gz","wt",newline="") as f:
        w=None
        for step in range(steps):
            for x in schedule.draw(rng,8,short,replay_quota=replay_quota,step=step,replay_routes=replay_routes):
                row=dict(step=step,**x)
                if w is None:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
                w.writerow(row)
                src=x["source"];r=x["row"]
                physical[src][r,x["t"],x["length"]]+=1
                episodes[src][schedule.episodes[r]["parent"]]+=1
                if src=="cf":
                    forks.add(schedule.episodes[r]["fork"])
                stats[src,x["mode"],x["route"],x["length"],x["granularity"],x["variant"]]+=1
    combined=episodes["expert"]+episodes["reverse"]
    parent_union=universe_episode["expert"]|universe_episode["reverse"]
    with gzip.open(out/f"sampling_{mode}_parent_episode.csv.gz","wt",newline="") as f:
        w=csv.writer(f)
        w.writerow(("source","parent_episode","exposures"))
        for source,book in sorted(universe_episode.items()):
            w.writerows((source,parent,episodes[source][parent]) for parent in sorted(book))
        w.writerows(("expert_and_replay",parent,combined[parent]) for parent in sorted(parent_union))
    result=dict(recipe=mode,steps=steps,total=steps*64,executed_training=False,
                source_per_batch={"expert":56-replay_quota,"cf":8,"reverse":replay_quota},
                combined_expert_replay_parent_episode=quant(combined,len(parent_union)),
                cf_forks=len(forks),
                coverage={s:dict(physical=quant(c,len(universe[s])),parent_episode=quant(episodes[s],len(universe_episode[s])))
                          for s,c in physical.items()},
                exposures=[dict(source=s,mode=m,route=r,length=n,granularity=g,variant=v,observations=k)
                           for (s,m,r,n,g,v),k in sorted(stats.items())])
    (out/f"sampling_{mode}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--compare-replay",action="store_true",help="compare both ratios with Replay text and short windows")
    a=p.parse_args()
    schedule=Schedule(a.root/"operations.sqlite")
    if a.compare_replay:
        for quota in (4,2):
            simulate(schedule,a.root,a.steps,True,replay_quota=quota,replay_routes=True)
    else:
        for short in (True,False):
            simulate(schedule,a.root,a.steps,short)
