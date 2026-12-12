from gpm import *
from native import reader
from torch.utils.data import Dataset
import torch,pyarrow.parquet as pq
from functools import lru_cache
NATIVE=['video','first_frame_image','prompt','action','action_mask','proprio','proprio_mask','video_mask']
@lru_cache(maxsize=36)
def task_reader(task):
 ds=reader(task)
 return ds,{Path(p).stem:i for i,p in enumerate(ds._episode_files)}
class CollaborativeDataset(Dataset):
 def __init__(self,split='train',policy=None,pilot=False):
  self.policy=yaml.safe_load((C/'sampling_policy.yaml').read_text()) if policy is None else policy
  allow=set(load(M/'split_manifest.json')[split])
  path=S/'pilot_windows.parquet' if pilot else M/'windows.parquet'
  self.table=pq.read_table(path,columns=['episode_uid','task_name','t','left_plan_id','right_plan_id','bucket','sample_weight'])
  import pyarrow.compute as pc,pyarrow as pa
  self.table=self.table.filter(pc.is_in(self.table['episode_uid'],value_set=pa.array(sorted(allow),type=pa.string())))
  self.weights=self.table['sample_weight'].to_numpy()
 def __len__(self):return len(self.table)
 def __getitem__(self,index):
  r=self.table.slice(int(index),1).to_pylist()[0];uid=r['episode_uid'];task=r['task_name'];t=r['t']
  ds,lookup=task_reader(task)
  native=ds._build_sample(lookup[uid.split('__')[-1]],t)
  sample={k:native[k] for k in NATIVE}
  guided=r['bucket']!='Base-replay'
  ids=[r[a+'_plan_id'] if guided else None for a in arms]
  sc=side(uid);inputs=sc.conditions(ids);targets=sc.targets(ids,t)
  sample.update({k:torch.from_numpy(v) for k,v in {**inputs,**targets}.items()})
  cfg=self.policy['language_dropout']
  if guided and (not cfg['guided_core_only'] or r['bucket']=='Guided-core') and cfg['enabled'] and task in cfg['sufficient_tasks'] and any(ids) and torch.rand(()).item()<cfg['initial_probability']:
   sample['prompt']='Execute the given collaborative motion plan.'
  return sample
