"""Inspect Train CF ZIP member tables without decoding archived videos."""

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import tarfile
import zipfile

from idm_book_data import write_json
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks


def scan(root,rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['shard']].append(r['path'])
    fields=Counter()
    archives=0
    for shard,paths in sorted(groups.items()):
        # Seeking within the uncompressed tar and opening the ZIP directory
        # avoids reading the large RGB payload of each selected NPZ.
        with tarfile.open(root/shard,'r:') as tar:
            index={m.name:m for m in tar}
            for name in paths:
                with tar.extractfile(index[name]) as member, zipfile.ZipFile(member) as bundle:
                    schema=tuple(sorted(p.removesuffix('.npy') for p in bundle.namelist()))
                    fields[schema]+=1
                    archives+=1
    return dict(total=archives,shards=len(groups),schema=[dict(fields=list(k),count=v) for k,v in fields.items()])


def run(output):
    db=Tracks()
    verify_split(db)
    try:
        split=db.splits['train']
        ids=set(split['contexts'])
        contexts=[r for r in map(json.loads,(db.cf/'contexts.jsonl').open()) if r['context_id'] in ids]
        samples=[db.samples[x] for x in split['samples']]
        found=scan(db.cf,samples)
        boundaries=scan(db.cf,contexts)
        assert found['total']==3436 and len(contexts)==len(ids)
        record=dict(branches=found,contexts=boundaries,split='train',scope='archive headers and Train metadata only',
                    sample_metadata=next(r for r in samples if r['sample_id']==2572),
                    summary='No full simulator state for future frames if branch schema contains only RGB, 8-D state and actions.')
        write_json('train_cf_field_audit.json',record,output)
        print(record,flush=True)
    finally:
        db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    run(p.parse_args().output)
