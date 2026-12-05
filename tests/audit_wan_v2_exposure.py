"""Operation-level Train audit of actual augmentation proposals and strict fork eligibility."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from wan_v2_train_geometry import INDEX
from wan_v2_batch import sketch

def run(out):
    rows=json.loads(INDEX.read_text())['records'];ops=[json.loads(l) for l in (out/'train_operations.jsonl').read_text().splitlines()]
    by=defaultdict(list);sources=defaultdict(Counter);samples=defaultdict(list);fork_ops={}
    for op in ops:by[op['row']].append(op)
    for i,group in by.items():
        row=rows[i]
        with h5py.File(row['path']) as f:
            for op in group:
                t=op['start'];j=op['object_id'];uv=f['arm_uv'][t:op['sketch_end']+1]
                masks=np.unpackbits(f['mask_bits'][t],axis=-1,count=128).astype(bool)
                others=[k for k in range(1,len(masks)) if j is None or k!=j+1]
                p,level,d=sketch(uv,[173,0,i,t],masks[others].any(0))
                samples[level].append(d)
                st=sources[row['source']];st['segments']+=1;st['windows']+=len(op['starts'])
                st['windows_'+op['grip']]+=len(op['starts'])
                st['completed_interaction_windows']+=len(op['starts'])*int(op['observed_outcome'])
                if op['operation'] in ('Pick','Place','Recovery') and not op['observed_outcome']:st['uncompleted_interaction_windows']+=len(op['starts'])
                if row['source']=='cf' and 0 in op['starts']:
                    fork_ops[row['episode']]=(row['fork_hash'],op['grip'])
    canon=Path(rows[0]['path']).parents[1]
    forks=json.loads((canon/'train_manifest.json').read_text())['forks']
    pairs=[p for f in forks for p in f['pairs'] if p['valid_pair'] and p['same_initial'] and p['start']==0
           and p['eef_last_px']>=4 and all(ep in fork_ops for ep in p['branches'])]
    assert all(fork_ops[a][0]==fork_ops[b][0] for a,b in (p['branches'] for p in pairs))
    report=dict(sources=dict(sources),sampled_operations=len(ops),augmentation={
        k:dict(proposed=len(v),nonzero=sum(d>1e-5 for d in v),mean_px=float(np.mean(v)),max_px=max(v))
        for k,v in samples.items()},strict_pairs=len(pairs),strict_distinct_forks=len({fork_ops[p['branches'][0]][0] for p in pairs}),
        strict_rules='Prior canonical valid_pair, same initial, start=0 and endpoint >=4px; both starts valid in V2.',
        represented_episodes={s:sum(rows[i]['source']==s for i in by) for s in ('cf','expert')})
    (out/'train_coverage.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__=='__main__':run(Path(sys.argv[1]))
