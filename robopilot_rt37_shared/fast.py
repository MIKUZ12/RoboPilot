from .data import TrainingRows as Base, WindowSampler, D, side, spatial, latent
from .reader import MAN
from openwam.dataloader.robotwin import _resolve_prompt
from functools import lru_cache
import numpy as np,torch,json
mask=torch.zeros(80,dtype=torch.bool)
mask[:10]=True;mask[34:44]=True
@lru_cache(96)
def state(u):
 folder=D/'states'
 return torch.from_numpy(np.load(folder/(u+'.npy'))),json.loads((folder/(u+'.json')).read_text())
def fast(row):
 u=row['episode_uid'];i=row['t'];a,text=state(u)
 ep=u.split('__')[-1]
 prompt=_resolve_prompt({ep+'.json':{'seen':text}},ep+'.hdf5','train',row['task_name'])
 left=len(a)-i
 assert left>=2 and a.shape[1]==80
 ix=torch.arange(1,33)
 features=spatial(row,*side(u))
 return dict(prompt=prompt,vae_latent=latent(u,i),proprio=a[i:i+1].clone(),proprio_mask=mask[None].clone(),
             action=a[(i+ix).clamp_max(len(a)-1)],action_mask=(ix<left)[:,None]&mask[None],
             video_mask=torch.arange(0,33,4)<left,**{k:torch.from_numpy(x) for k,x in features.items()})
class TrainingRows(Base):
 def __getitem__(self,i):
  if not self.preencoded:return super().__getitem__(i)
  return fast(self.table.slice(int(i),1).to_pylist()[0])
