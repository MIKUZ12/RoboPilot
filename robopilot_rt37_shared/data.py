from .reader import D,reader
from dynamic import arms,cfg,load
from build37 import center_curves
from v36_dataset import spatial,NATIVE
from dataset37 import WindowSampler,collate
from functools import lru_cache
import torch,numpy as np,pyarrow as pa,pyarrow.parquet as pq,os
from robopilot.vae_cache import SHAPE,RECORD_BYTES
class Side:
 def __init__(self,uid,seq,z):
  self.uid=uid
  self.xy={a:z[a+'_canvas'] for a in arms}
  self.pv={a:z[a+'_path_valid'] for a in arms}
  self.visible={a:z[a+'_projection_valid'] for a in arms}
  self.n=len(self.xy['left'])
  self.pm=center_curves(self.xy,seq)
  self.masks={k:z[k] for k in z if k.startswith('ref')}
  refs={}
  for s in seq:
   if s['reference']:refs[s['reference']]=s['instance']
  rng=np.random.default_rng(list(uid.encode()))
  ids=dict(zip(sorted(set(refs.values())),rng.permutation(len(set(refs.values())))+1))
  self.labels={k:ids[v] for k,v in refs.items()}
 def mask(self,ef,t):
  k=ef+'_'+str(t)
  if k not in self.masks:return None
  m=np.zeros((240,320),np.uint8);x,y=self.masks[k];m[y,x]=255
  return m
 def segment_mask(self,s,t):return self.mask(s['reference'],t)

@lru_cache(8)
def side(uid):
 f=D/'annotations'/uid
 seq=load(f.with_suffix('.json'))['segments']
 with np.load(f.with_suffix('.npz')) as z:sc=Side(uid,seq,z)
 return sc,seq

def latent(uid,t):
 with (D/'cache'/(uid+'.bf16')).open('rb',buffering=0) as f:
  b=os.pread(f.fileno(),RECORD_BYTES,t*RECORD_BYTES)
 if len(b)!=RECORD_BYTES:raise IOError((uid,t))
 return torch.frombuffer(bytearray(b),dtype=torch.bfloat16).view(SHAPE)

def sample(row,preencoded):
 uid=row['episode_uid'];r,idx=reader(row['task_name'],preencoded)
 raw=r._build_sample(idx[uid.split('__')[-1]],row['t'])
 native={k:raw[k] for k in NATIVE}
 if preencoded:
  del native['video'],native['first_frame_image']
  native['vae_latent']=latent(uid,row['t'])
 features=spatial(row,*side(uid))
 return {**native,**{k:torch.from_numpy(x) for k,x in features.items()}}

class TrainingRows(torch.utils.data.Dataset):
 def __init__(self,split='train',preencoded=True):
  if split!='train':raise ValueError('Only the 2500 official training episodes are indexed')
  self.table=pq.read_table(D/'manifests/windows.parquet')
  self.preencoded=preencoded
 def __len__(self):return len(self.table)
 def __getitem__(self,i):
  return sample(self.table.slice(int(i),1).to_pylist()[0],self.preencoded)
