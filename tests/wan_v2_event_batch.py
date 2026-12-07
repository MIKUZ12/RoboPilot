"""Full16 Event data input. The sealed global schedule is sliced only after sampling."""
import json
import gzip
from hashlib import file_digest
from pathlib import Path

import numpy as np

from wan_v2_batch import Windows
from wan_v2_event_contract import load_window


def lines(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f:
        yield from map(json.loads,f)


class EventWindows(Windows):
    def __init__(self,out):
        plan=json.loads((out/'candidate_config.json').read_text())
        release=Path(plan['event_release'])
        with (release/'manifest.json').open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==plan['event_release_sha256']
        self.rows={r['row']:r for r in lines(Path(plan['episode_index']))}
        self.windows=list(lines(release/'expert_16_index.jsonl.gz'))
        if plan['cf_per_rank']:
            self.windows+=list(lines(release/'cf_16_index.jsonl.gz'))
        self.ops={o['id']:o for o in lines(release/'expert_operations_raw.jsonl.gz')}
        if plan['cf_per_rank']:
            needed={w['operation_id'] for w in self.windows if w['source']=='cf'}
            self.ops.update({o['id']:o for o in lines(Path(plan['cf_operations'])) if o['id'] in needed})
        self.curves={o['operation_id']:(o['path'],o['metrics']['model_peak_px'])
                     for o in lines(release/'expert_very_light_bank.jsonl.gz') if o['eligible']}
        self.schedule=np.load(out/'global_schedule.npz')
        self.ids=self.schedule['ids'];self.aug=self.schedule['aug']
        assert self.ids.shape==self.aug.shape==(10000,64)
        self.cf_per_rank=plan['cf_per_rank']
        self.pair_anchors={}
        with (release/'cf_62_raw_pairs_rechecked.csv').open(encoding='utf-8-sig') as f:
            from csv import DictReader
            for i,r in enumerate(DictReader(f)):
                for k in ('a_id','b_id'):
                    self.pair_anchors.setdefault((r[k],int(r['physical_t'])),[]).append([i,k[0]])

    def draw(self,step,rank):
        assert 1<=step<=len(self.ids) and 0<=rank<8
        slot=slice(rank*8,(rank+1)*8)
        return [(self.windows[i],bool(a)) for i,a in zip(self.ids[step-1,slot],self.aug[step-1,slot],strict=True)]

    def load(self,entry):
        w,aug=entry
        op=self.ops[w['operation_id']]
        row=self.rows[w['row']]
        assert w['source']==op['source']==row['source'] and w['length']==16
        assert w['row']==op['row'] and row['episode']==w['episode'] and w['task']==row['task']
        mag=0.
        if aug:
            assert w['source']=='expert'
            path,mag=self.curves[op['id']]
            op=op | {'path':path}
        views,fields,action,arm,obj=load_window(row,op,w['t'],16)
        assert fields[-1].all()
        meta=dict(source=w['source'],row=w['row'],task=w['task'],episode=w['episode'],operation=op['operation'],
                  operation_id=op['id'],op_start=op['start'],t=w['t'],length=16,grip=op['terminal'],object=op['object'],
                  fork=w.get('fork_hash'),context=w.get('context'),event=w['bucket'],start_mask=w['start_mask'],
                  future_mask=w['future_mask'],cf_category=w.get('cf_category'),
                  pair_arms=self.pair_anchors.get((op['id'],w['t']),[]),
                  aug_proposal='expert_light_1_2px' if aug else 'raw',aug_max_px=mag)
        return views,fields,action,arm,obj,meta


def build_windows(out):
    if json.loads((out/'candidate_config.json').read_text()).get('event_release'):
        return EventWindows(out)
    return Windows(out)
