from .reader import episodes,reader,D
from .index import one
from .verify import check,per_episode
from .data import sample
from .fast import fast
from .report import panel
import torch,random
from pathlib import Path
def main():
 task=episodes()[0];w,meta,segments=one(task)
 print(task['episode_uid'],per_episode([w]))
 for i in [0,45,90,len(w)-1]:
  row=w.slice(i,1).to_pylist()[0]
  random.seed(i);x=sample(row,False)
  random.seed(i);y=fast(row)
  check(row,x);check(row,y)
  for k in y:
   if k!='vae_latent':assert (torch.equal(x[k],y[k]) if torch.is_tensor(y[k]) else x[k]==y[k]),k
  print(i,row['quality'],y['action'].shape,y['vae_latent'].shape)
  if i==45:(D/'reports/pilot.html').write_text(panel(row,task))
if __name__=='__main__':main()
