"""Bind all 44 eligible matched windows to predeclared operations without using predictions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from wan_v2_train_geometry import ROOT
from wan_v2_runtime import Operation
PRIOR=ROOT/'experiments/wan-v1-action-capacity-nF1lcnY5/registered_windows'


def main(out):
    pairs=json.loads((out/'Val-v2-spatial.json').read_text())['pairs']
    records=[]
    for idx,digest in json.loads((PRIOR/'seal.json').read_text()).items():
        p=PRIOR/f'{idx}.json';assert sha256(p.read_bytes()).hexdigest()==digest
        r=json.loads(p.read_text())
        if not r['eligible']:continue
        route=next(pair for pair in pairs if pair['task']==r['task'] and pair['demo']==r['demo'])
        forward=route['branches'][0]
        typ='Pick' if r['stage'] in ('approach','grasp') else 'Place'
        intent=next(op for op in forward if op['object']==r['target'] and op['operation']==typ)
        Operation.from_record(intent)
        records.append(dict(registration=str(p),registration_sha256=digest,stage=r['stage'],task=r['task'],demo=r['demo'],
                            start=r['start'],target=r['target'],operation=intent))
    assert len(records)==44
    name=out/'local44.json';name.write_text(json.dumps(records))
    (out/'local44.sha256').write_text(sha256(name.read_bytes()).hexdigest()+'  '+name.name+'\n')
    print(Counter(r['stage'] for r in records))
if __name__=='__main__':main(Path(sys.argv[1]))
