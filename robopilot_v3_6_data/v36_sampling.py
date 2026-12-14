"""Explicit opt-in to the existing sampler for V3.6 only. No global manifest overrides."""
from v36_dataset import DynamicDataset, np
from robopilot.sampling import WindowSampler as BaseSampler, phase_probs, BUCKETS

TrainingRows=DynamicDataset

class WindowSampler(BaseSampler):
 def __init__(self, dataset, cfg, rank, world, batch, seed):
  if not cfg['conflict_as_replay']:
   raise ValueError('DynamicDataset masks conflicts at issue')
  tab=dataset.table
  labels=tab['quality'].to_numpy()
  phase=cfg['interaction_phase_sampling']
  def codes(a):
   return np.unique(tab[a+'_entity'].to_numpy(),return_inverse=True)[1].reshape(-1)
  pairs=16*codes('left')+codes('right')
  self.groups=[];self.stats={}
  for label,k in BUCKETS.items():
   idx=np.flatnonzero(labels==label)
   if not len(idx) and cfg[k]>0:raise ValueError('Empty bucket '+label)
   if not len(idx):continue
   if phase['enabled'] and label in ('Core','Transition'):
    ids,n=np.unique(pairs[idx],return_counts=True);p=phase_probs(n,phase)
    self.groups.extend((idx[pairs[idx]==i],q*cfg[k]) for i,q in zip(ids,p))
    ratio=float(np.max(p*len(idx)/n))
   else:
    self.groups.append((idx,cfg[k]));ratio=1.
   self.stats[label]=dict(rows=len(idx),fraction=cfg[k],max_phase_density=ratio)
  self.probs=np.array([p for _,p in self.groups])
  if not np.isclose(self.probs.sum(),1) or np.any(self.probs<0):raise ValueError('Invalid mixture')
  self.seed,self.rank,self.world,self.batch=seed,rank,world,batch
  self.steps=len(dataset)//(world*batch);self.n=self.steps*world*batch
  self.offset=self.epoch=0
