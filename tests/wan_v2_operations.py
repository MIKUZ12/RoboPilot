"""Build operation candidates before selecting valid 17-observation training windows."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import h5py
import numpy as np

from wan_v2_train_geometry import INDEX


def operations(f,row):
    cmd=np.sign(f['actions'][:,-1])
    held=f['held'][:].astype(bool)
    xyz=f['objects'][:];pad=f['arm_xyz'][:]
    uv=f['arm_uv'][:]; names=f['names'].asstr()[:].tolist()
    explicit=row.get('object_name')
    assert explicit is None or explicit in names
    bound=names.index(explicit) if explicit else None
    limit=len(cmd)
    switches=np.flatnonzero(np.diff(cmd))+1
    events=switches.tolist()
    if cmd[0]==1 and not held[0].any():events.insert(0,0)
    spans=[];cursor=0;held_id=None
    def add(start,end,kind,obj,sketch_end,terminal,completed,event=None):
        if end>start:
            spans.append((start,end,kind,obj,sketch_end,terminal,completed,event))
    for i,event in enumerate(events):
        if event<cursor:continue
        stop=events[i+1] if i+1<len(events) else limit
        if cmd[event]>0:
            candidates=[]
            for j in range(len(names)):
                if bound is not None and j!=bound:continue
                hits=np.flatnonzero(held[event+1:stop+1,j])
                if not len(hits):continue
                first=event+1+int(hits[0])
                for t in range(first+2,stop+1):
                    if t>first and not held[t-2:t+1,j].all():continue
                    if xyz[t,j,2]-xyz[first,j,2]>=.02:
                        candidates.append((t,j,first));break
            if candidates:
                end,j,contact=min(candidates)
                add(cursor,end,'Pick',j,contact,'CLOSE',True,event);cursor=end;held_id=j
            else:
                # Keep failed close/open attempts separate from successful picks.
                if stop==limit:
                    # A failed, unverified close is not a completed pick or free motion.
                    cursor=stop;held_id=None;continue
                # The subsequent reopen is the observable recovery; do not label the failed pick.
                cursor=stop;held_id=None
        else:
            if held_id is None:
                recent=held[max(0,event-8):event+1].any(0)
                ids=np.flatnonzero(recent)
                if len(ids)==1:held_id=int(ids[0])
            j=held_id
            if j is not None and (bound is None or bound==j):
                released=next((t for t in range(event+3,stop+1) if not held[t-2:t+1,j].any()),None)
                end=min(stop,(released+4) if released is not None else stop)
                add(cursor,end,'Place',j,event,'OPEN',released is not None,event)
                cursor=end;held_id=None
            elif cursor==event and event>0:
                end=min(event+16,stop)
                add(cursor,end,'Recovery',bound,end,'OPEN',False,event)
                cursor=end
    if cursor<limit and np.all(cmd[cursor:]==cmd[-1]):
        add(cursor,limit,'Free Motion',held_id if held_id is not None else bound,limit,
            'CLOSE' if cmd[-1]>0 else 'OPEN',False)
    eligible={int(w[0]) for w in row['windows']}
    for start,end,kind,obj,sketch_end,terminal,complete,event in spans:
        sketch_end=max(start,min(end,sketch_end));points=uv[start:sketch_end+1]
        valid=[t for t in range(start,end-15) if t in eligible]
        if not valid:continue
        if not np.isfinite(points).all() or ((points<0)|(points>127)).any():continue
        counts=Counter()
        for t in valid:
            if t+16==end:counts['finishing']+=1
            if np.any(np.diff(cmd[t:t+16])):counts['switch']+=1
            if terminal=='CLOSE' and obj is not None:
                near=np.linalg.norm(pad[t]-xyz[t,obj])<=.06
                counts['close_near' if near else 'close_far']+=1
                if not near and (cmd[t:t+16]<0).all():counts['close_far_all_open']+=1
            if complete:counts['completed_operation']+=1
        yield dict(task=row['task'],episode=row['episode'],source=row['source'],start=start,end=end,
                   sketch_end=sketch_end,operation=kind,object_id=obj,target=names[obj] if obj is not None else None,
                   grip=terminal,observed_outcome=complete,event=event,starts=valid,counts=dict(counts),
                   fork_hash=row.get('fork_hash'))


def main(out):
    rows=json.loads(INDEX.read_text())['records']
    summary=defaultdict(Counter);n=0;acc=np.zeros(8);sq=np.zeros(8);forks=defaultdict(set)
    with (out/'train_operations.jsonl').open('x') as target:
        for idx,r in enumerate(rows):
            with h5py.File(r['path']) as f:
                q=f['proprio'][:].astype(np.float64)
                if 'frame_ok' in f:q=q[f['frame_ok'][:].astype(bool)]
                n+=len(q);acc+=q.sum(0);sq+=(q*q).sum(0)
                for op in operations(f,r):
                    op['row']=idx
                    print(json.dumps(op),file=target)
                    s=summary[r['source']+'/'+op['operation']]
                    s['operations']+=1;s['windows']+=len(op['starts']);s.update(op['counts'])
                    if r['source']=='cf' and 0 in op['starts']:forks[r['fork_hash']].add(r['episode'])
    stats=dict(counts={k:dict(v) for k,v in summary.items()},mean=(acc/n).tolist(),
               std=np.sqrt(sq/n-(acc/n)**2).tolist(),
               shared_hash_with_multiple_admitted_starts=sum(len(x)>1 for x in forks.values()))
    (out/'operation_stats.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
