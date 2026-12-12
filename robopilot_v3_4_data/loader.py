"""Static conditions, separate future targets and the unmodified native sample."""
from unified import sidecar,cfg,MAN,arms,load
from dataset import task_reader,NATIVE
import torch
import pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc

class UnifiedDataset(torch.utils.data.Dataset):
 def __init__(self,split='train',*,language_dropout=None,replay_as_base=False):
  self.dropout=cfg['sampling']['language_dropout'] if language_dropout is None else language_dropout
  self.replay_as_base=replay_as_base
  allow=load(MAN/'split_manifest.json')[split]
  table=pq.read_table(MAN/'windows.parquet',columns=['episode_uid','task_name','t','left_plan_id','right_plan_id','quality'])
  self.table=table.filter(pc.is_in(table['episode_uid'],value_set=pa.array(allow,pa.string())))
 def __len__(self):return len(self.table)
 def __getitem__(self,index):
  r=self.table.slice(int(index),1).to_pylist()[0]
  uid,task,t=r['episode_uid'],r['task_name'],r['t']
  ds,lookup=task_reader(task)
  native=ds._build_sample(lookup[uid.split('__')[-1]],t)
  sample={k:native[k] for k in NATIVE}
  ids=[r[a+'_plan_id'] for a in arms]
  if self.replay_as_base and r['quality']=='Replay':ids=[None,None]
  sc=sidecar(uid)
  data={**sc.conditions(ids),**sc.targets(ids,t)}
  modes=data.pop('guidance_type')
  sample.update({k:torch.from_numpy(v) for k,v in data.items()},guidance_type=modes)
  policy=self.dropout
  if policy and policy['enabled'] and r['quality']=='Core' and all(ids) and task in policy['sufficient_tasks']:
   kind='eef_only' if 'eef_only' in modes else 'collaborative'
   if torch.rand(()).item()<policy[kind]:
    sample['prompt']=policy['reduced'][task] if kind=='eef_only' else 'Execute the given collaborative motion plan.'
  return sample
