"""Count the deterministic eight-rank schedule without counting any simulated exposures as training."""
from collections import Counter
from pathlib import Path
import json,sys
from wan_v2_batch import Windows

def main(out):
    cfg=json.loads((out/'candidate_config.json').read_text())
    steps=cfg['steps'];world=cfg['world']
    ds=Windows(out);assert ds.aug_bank
    totals=Counter();seen=set();strict=Counter()
    for step in range(1,steps+1):
        for rank in range(world):
            entries=ds.draw(step,rank)
            assert Counter(op['source'] for op,_,_ in entries)=={'cf':3,'expert':5}
            for o,t,seed in entries:
                totals[o['source'],o['operation'],o['grip'],seed[4]]+=1
                seen.add((o['row'],t))
                if t==0 and o['source']=='cf':strict[o['fork_hash'],o['episode']]+=1
    d=dict(status='planned_only',batch_count=steps,unique_episode_windows=len(seen),shared_exposures=sum(totals.values()),
           counter={'/'.join(map(str,k)):v for k,v in totals.items()},cf_start_episode_count=len(strict))
    assert d['shared_exposures']==steps*cfg['global_batch_per_loss']
    (out/'expected_sampler_counts.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
