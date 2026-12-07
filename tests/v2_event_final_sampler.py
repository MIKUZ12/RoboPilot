"""Operation-first candidate sampler. No final weights are defined here."""
from collections import defaultdict
import numpy as np


class EventBalancedSampler:
    def __init__(self,records,seed):
        self.index=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        self.rng=np.random.default_rng(seed)
        for w in records:
            # Includes length band but physically equivalent condition variants share a key.
            self.index[w['pool'],w['length']<16,w['bucket']][w['row']][w['operation_id']].append(w)
        self.lookup={}
        for key,episodes in self.index.items():
            self.lookup[key]=(tuple(episodes),{k:(tuple(v),v) for k,v in episodes.items()})

    def draw(self,batch_size,source_weights,event_weights,tail_ratio):
        pools,weights=zip(*[(k,v) for k,v in source_weights.items() if v>0],strict=True)
        weights=np.asarray(weights);weights=weights/weights.sum()
        selected=[]
        rows,forks,anchors=set(),set(),set()
        for _ in range(batch_size):
            pool=pools[self.rng.choice(len(pools),p=weights)]
            tail=bool(self.rng.random()<tail_ratio)
            choices=[(k,p) for k,p in event_weights.items() if p and (pool,tail,k) in self.lookup]
            if not choices:
                tail=not tail
                choices=[(k,p) for k,p in event_weights.items() if p and (pool,tail,k) in self.lookup]
            if not choices:
                raise ValueError(f'no candidate data for {pool}')
            buckets,p=zip(*choices,strict=True)
            prob=np.asarray(p)/sum(p)
            for _attempt in range(1024):
                key=pool,tail,buckets[self.rng.choice(len(buckets),p=prob)]
                episodes,lookup=self.lookup[key]
                row=episodes[self.rng.integers(len(episodes))]
                if row in rows:
                    continue
                ids,windows=lookup[row]
                op=ids[self.rng.integers(len(ids))]
                options=windows[op]
                w=options[self.rng.integers(len(options))]
                anchor=row,w['t']
                fork=(w['task'],w['context'],w['fork_hash']) if w['fork_hash'] else None
                if anchor in anchors or (fork and fork in forks):
                    continue
                selected.append(w)
                anchors.add(anchor);rows.add(row)
                if fork:
                    forks.add(fork)
                break
            else:
                raise RuntimeError(f'sampling caps blocked {pool}; adjust the requested source/length quota')
        return selected


def bind_path(operation,path_record,variant='raw'):
    """Attach exactly one fixed path version for all windows in the operation."""
    if variant=='raw':
        path=path_record['raw']
    elif variant.startswith('clean:'):
        path=path_record['clean'][variant.split(':',1)[1]]
    elif variant.startswith('aug:'):
        path=path_record['augmentation'][variant.split(':',1)[1]]
    else:
        raise ValueError(variant)
    return operation | {'path':path['uv'],'path_variant':variant}
