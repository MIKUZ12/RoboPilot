"""Exact global slots, event-first hierarchical sampling, and full-budget simulation."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import accumulate
from pathlib import Path
from random import Random

import numpy as np

from v2_event_final_build import dump, lines
from v2_event_final_index import write


WEIGHTS={'Grasp':2.,'Lift':2.,'Release':2.,'Place Alignment':1.5,'Handoff':1.5,
         'Other':.75,'Approach':1.,'Alignment':1.,'Transport':1.}
CF_CLASSES=('A_interaction','B_held','B_free')
CF_SEQUENCE=((3,3,2),(3,3,2),(4,3,1),(3,4,1),(3,3,2))
A_SKETCH=(10,9,10,9,10)
B_SKETCH=(8,9,8,9,8)
STEPS=8000


class Pools:
    def __init__(self,windows):
        index=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
        for w in windows:
            groups=[w['source']]
            if w['source']=='cf':
                groups.append(w['cf_category'])
            for g in groups:
                index[g][w['bucket']][w['row']][w['operation_id']].append(w)
        self.pools={}
        for group,buckets in index.items():
            self.pools[group]={b:(tuple(eps),{i:(tuple(ops),ops) for i,ops in eps.items()})
                               for b,eps in buckets.items()}
        self.event_choices={group:(tuple(values),tuple(accumulate(WEIGHTS[b] for b in values)))
                            for group,values in self.pools.items()}

    @staticmethod
    def fork(w):
        return (w['task'],w['context'],w['fork_hash']) if w['fork_hash'] is not None else None

    def one(self,group,rows,forks,rng):
        buckets,weights=self.event_choices[group]
        # Select the event first. Episode rejection operates inside that event only.
        order=[]
        for _ in range(len(buckets)):
            available=[b for b in buckets if b not in order]
            ev=rng.choices(available,weights=[WEIGHTS[b] for b in available],k=1)[0]
            order.append(ev)
            ids,d=self.pools[group][ev]
            def ok(i):
                op_ids,ops=d[i]
                fk=self.fork(ops[op_ids[0]][0])
                return i not in rows and (fk is None or fk not in forks)
            for _ in range(32):
                row=rng.choice(ids)
                if ok(row):
                    break
            else:
                eligibility=[i for i in ids if ok(i)]
                if not eligibility:
                    continue
                row=rng.choice(eligibility)
            op_ids,ops=d[row]
            out=rng.choice(ops[rng.choice(op_ids)])
            rows.add(row)
            fk=self.fork(out)
            if fk is not None:
                forks.add(fk)
            return out
        raise RuntimeError(f'fixed slot cannot be filled for {group} under global cap')


def sample_batch(pools, scenario, step, augment_ops, sample_rng, path_rng):
    exp_a=scenario=='Exp_A'
    rows=set(); forks=set()
    cf_groups=[]
    if not exp_a:
        if scenario=='Exp_B_natural':
            cf_groups=['cf']*8
        elif scenario=='Exp_B_targeted':
            cf_groups=[cat for cat,n in zip(CF_CLASSES,CF_SEQUENCE[step%5],strict=True) for _ in range(n)]
            sample_rng.shuffle(cf_groups)
        else:
            raise ValueError(scenario)
    experts=[pools.one('expert',rows,forks,sample_rng) for _ in range(64-len(cf_groups))]
    counterfactual=[pools.one(g,rows,forks,sample_rng) for g in cf_groups]
    batch=experts+counterfactual
    assert len(batch)==len(rows)==64 and len(forks)==len(counterfactual)
    n=(A_SKETCH if exp_a else B_SKETCH)[step%5]
    slots=[i for i,w in enumerate(experts) if w['operation_id'] in augment_ops]
    if len(slots)<n:
        raise RuntimeError(f'not enough eligible Expert sketches for fixed 15% at step {step}')
    used=set(path_rng.sample(slots,n))
    # Curve choice occurs after drawing physical windows. It does not affect event or episode sampling.
    return [(w,'expert_light_1_2px' if j in used else 'raw') for j,w in enumerate(batch)]


def moments(counts, universe):
    arr=np.asarray([counts[k] for k in universe],dtype=np.int64)
    positive=arr[arr>0]
    total=int(arr.sum())
    covered=len(positive)
    return dict(eligible=len(arr),covered=covered,zero=len(arr)-covered,zero_ratio=(len(arr)-covered)/len(arr) if len(arr) else None,
                draws=total,repeat_ratio=1-covered/total if total else None,
                p50_nonzero=float(np.percentile(positive,50)) if covered else None,
                p95_nonzero=float(np.percentile(positive,95)) if covered else None,
                max_nonzero=int(positive.max()) if covered else None)


def main(out):
    windows=list(lines(out/'expert_16_index.jsonl.gz'))+list(lines(out/'cf_16_index.jsonl.gz'))
    assert len({(w['row'],w['t'],w['length']) for w in windows})==len(windows)
    assert all(w['length']==16 for w in windows)
    sk=set(x['operation_id'] for x in lines(out/'expert_very_light_bank.jsonl.gz') if x['eligible'])
    pools=Pools(windows)
    physical=lambda w:(w['row'],w['t'],w['length'])
    groups=defaultdict(list)
    for w in windows:
        groups[w['source']].append(w)
        if w['source']=='cf':
            groups[w['cf_category']].append(w)
    details=[]; scope=[]; event=[]; ratios=[]
    for scenario in ('Exp_A','Exp_B_natural','Exp_B_targeted'):
        cs=Counter(); ep=Counter(); fork=Counter(); cat_ep=Counter();cat_fork=Counter()
        variant=Counter();events=Counter(); src=Counter();cats=Counter()
        srng=Random(20261208);vrng=Random(20261209)
        with gzip.open(out/f'{scenario}_batch_audit.csv.gz','wt',newline='',compresslevel=3) as dest:
            writer=csv.writer(dest)
            writer.writerow(['step','expert','cf','unique_episodes','unique_cf_forks','A_interaction','B_held','B_free','expert_light'])
            for step in range(STEPS):
                batch=sample_batch(pools,scenario,step,sk,srng,vrng)
                step_source=Counter();step_category=Counter();step_light=0
                for w,p in batch:
                    s=w['source'];f=Pools.fork(w)
                    cs[physical(w)]+=1;ep[w['row']]+=1;src[s]+=1
                    step_source[s]+=1;variant[s,p]+=1;events[s,w['bucket']]+=1
                    step_light+=p!='raw'
                    if f is not None:
                        cat=w['cf_category']
                        fork[f]+=1
                        cats[cat]+=1;cat_ep[cat,w['row']]+=1;cat_fork[cat,f]+=1;step_category[cat]+=1
                        events[cat,w['bucket']]+=1
                assert step_source['expert']==(64 if scenario=='Exp_A' else 56)
                assert step_source['cf']==(0 if scenario=='Exp_A' else 8)
                writer.writerow([step+1,step_source['expert'],step_source['cf'],64,step_source['cf'],
                                 *(step_category[k] for k in CF_CLASSES),step_light])
        assert sum(cs.values())==512000 and src['expert']*.15==variant['expert','expert_light_1_2px']
        if scenario=='Exp_B_targeted':
            assert [cats[k] for k in CF_CLASSES]==[25600,25600,12800]
        ratios.append(dict(scenario=scenario,steps=STEPS,batch=64,draws=sum(cs.values()),expert=src['expert'],cf=src['cf'],
                           expert_raw=variant['expert','raw'],expert_light=variant['expert','expert_light_1_2px'],
                           cf_raw=variant['cf','raw'],**{k:cats[k] for k in CF_CLASSES}))
        for group,items in groups.items():
            keys={physical(w) for w in items};eps={w['row'] for w in items}
            counts=ep
            fk_count=fork
            if group in CF_CLASSES:
                counts=Counter({i:cat_ep[group,i] for i in eps})
                fk_count=Counter({f:cat_fork[group,f] for f in {Pools.fork(w) for w in items}})
            scope.append(dict(scenario=scenario,group=group,unit='window',**moments(cs,keys)))
            scope.append(dict(scenario=scenario,group=group,unit='episode',**moments(counts,eps)))
            if group!='expert':
                scope.append(dict(scenario=scenario,group=group,unit='fork',**moments(fk_count,{Pools.fork(w) for w in items})))
        for (s,ev),n in sorted(events.items()):
            total=src[s] if s in ('expert','cf') else cats[s]
            event.append(dict(scenario=scenario,group=s,event=ev,draws=n,source_or_category_total=total,share=n/total))
        with gzip.open(out/f'{scenario}_window_exposure.csv.gz','wt',newline='',compresslevel=3) as dest:
            writer=csv.writer(dest)
            writer.writerow(['row','episode','t','valid_length','source','cf_category','draws'])
            for w in windows:
                writer.writerow([w['row'],w['episode'],w['t'],16,w['source'],w.get('cf_category'),cs[physical(w)]])
        print(scenario,src,cats,flush=True)
    write(out/'sampling_exact_budgets.csv',ratios)
    write(out/'sampling_exposure_distributions.csv',scope)
    write(out/'sampling_event_exposure.csv',event)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
