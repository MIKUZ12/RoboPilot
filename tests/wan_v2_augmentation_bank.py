"""Prepare admissible per-operation variants; sampling rejected proposals as exact biases quotas."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import h5py
import numpy as np
from wan_v2_batch import sketch
from wan_v2_train_geometry import INDEX


def qualify(item):
    op,path=item
    with h5py.File(path) as f:
        t=op['start'];uv=f['arm_uv'][t:op['sketch_end']+1]
        mask=np.unpackbits(f['mask_bits'][t],axis=-1,count=128).astype(bool)
    keep=[k for k in range(1,len(mask)) if k!=1+(op['object_id'] if op['object_id'] is not None else -1)]
    blocked=mask[keep].any(0)
    variants=[[],[],[]];magnitudes=[[],[],[]]
    for level in range(3):
        for trial in range(1 if level==0 else 12):
            seed=[173,op['row'],op['start'],trial,level]
            _,_,mag=sketch(uv,seed,blocked)
            if level==0 or mag>0:
                variants[level].append(seed);magnitudes[level].append(mag)
                if len(variants[level])==2:break
    return dict(row=op['row'],start=op['start'],seeds=variants,offsets=magnitudes,source=op['source'],kind=op['operation'])


def main(out):
    rows=json.loads(INDEX.read_text())['records'];ops=[json.loads(l) for l in (out/'train_operations.jsonl').read_text().splitlines()]
    tmp=out/'augmentation_bank.partial';counts=Counter();offsets=[[],[],[]]
    with ProcessPoolExecutor(8) as pool,tmp.open('x') as f:
        for r in pool.map(qualify,((op,rows[op['row']]['path']) for op in ops),chunksize=12):
            for level,seeds in enumerate(r['seeds']):
                if seeds:counts[r['source'],r['kind'],level]+=1
                offsets[level].extend(r['offsets'][level])
            print(json.dumps(r),file=f)
    assert all(counts[s,k,l]>0 for s in ('cf','expert') for k in ('Pick','Place','Free Motion','Recovery') for l in range(3)),counts
    (out/'augmentation_bank_summary.json').write_text(json.dumps(dict(eligible_by_source_operation_level={'/'.join(map(str,k)):v for k,v in counts.items()},
        actual_pixel_ranges=[np.quantile(v,[0,.5,1]).tolist() for v in offsets],level_distribution=[.5,.3,.2]),indent=2))
    os.link(tmp,out/'augmentation_bank.jsonl');tmp.unlink()
if __name__=='__main__':main(Path(sys.argv[1]))
