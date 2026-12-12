from entities import INDEX,OLD,arms,load,side
from dataset import NATIVE,task_reader
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
import torch

class EntityDataset(torch.utils.data.Dataset):
    def __init__(self,split='train',manifest=None):
        allow=pa.array(load(OLD/'split_manifest.json')[split],pa.string())
        table=pq.read_table(manifest or INDEX/'windows.parquet',columns=['episode_uid','task_name','t','left_plan_id','right_plan_id'])
        self.table=table.filter(pc.is_in(table['episode_uid'],value_set=allow))
    def __len__(self):return len(self.table)
    def __getitem__(self,index):
        r=self.table.slice(int(index),1).to_pylist()[0]
        uid=r['episode_uid'];t=r['t'];ds,lookup=task_reader(r['task_name'])
        raw=ds._build_sample(lookup[uid.split('__')[-1]],t)
        out={k:raw[k] for k in NATIVE}
        ids=[r[a+'_plan_id'] for a in arms]
        sc=side(uid)
        out.update({k:torch.from_numpy(v) for k,v in {**sc.inputs(ids),**sc.targets(ids,t)}.items()})
        return out

def collate(samples):
    """Pad only the segment axis. Preserve the final active slot and native image lists."""
    width=max(s['entity_types'].shape[1] for s in samples)
    npoints=max(s['entity_paths'].shape[2] for s in samples)
    batch={}
    for k in samples[0]:
        values=[]
        for s in samples:
            x=s[k]
            if k not in NATIVE and k!='plan_present':
                target=k.startswith('future_gpm')
                dim=2 if target else 1
                extra=width-s['entity_types'].shape[1]
                if extra:
                    shape=list(x.shape);shape[dim]=extra
                    blank=x.new_zeros(shape)
                    if target:x=torch.cat([x[:,:,:-1],blank,x[:,:,-1:]],dim=dim)
                    else:x=torch.cat([x,blank],dim=dim)
            if k in ('entity_paths','point_present') and x.shape[2]<npoints:
                shape=list(x.shape);shape[2]=npoints-x.shape[2];x=torch.cat([x,x.new_zeros(shape)],dim=2)
            values.append(x)
        batch[k]=torch.stack(values) if torch.is_tensor(values[0]) else values
    return batch
