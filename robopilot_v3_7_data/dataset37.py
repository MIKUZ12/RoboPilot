"""V3.7 Loader. Read existing native data and sparse attachment instructions."""
from functools import lru_cache
from v36_dataset import (DynamicDataset,CleanSide,spec,spatial,issued,collate,NATIVE,task_reader,torch,
                         arms,load,np,cv2,line,cfg,norm,A)
from grasp37 import ROOT37,C
from build37 import center_curves,MAN,ANN
from v36_sampling import WindowSampler

@lru_cache(maxsize=48)
def segments(uid,physical,reviewed,refined):
 return load(ANN/(uid+'.json'))['segments'] if refined else spec(uid,physical,reviewed)

@lru_cache(maxsize=32)
def pngs(uid,ef):
 with np.load(A/uid/'object_masks'/(ef+'.npz')) as a:return a['png'],a['offsets']

@lru_cache(maxsize=96)
def foreground(uid,ef,i):
 png,off=pngs(uid,ef)
 assert 0<=i<len(off)-1 and off[i]<off[i+1]
 im=cv2.imdecode(png[off[i]:off[i+1]],0)
 n,labels,stats,_=cv2.connectedComponentsWithStats(im,8)
 assert n>1
 return ((labels==(1+stats[1:,4].argmax()))*255).astype('uint8')
class RefinedSide(CleanSide):
 def segment_mask(self,s,t):
  if t!=s['reference_frame'] and t not in s['mask_frames']:return None
  return foreground(self.uid,s['reference'],int(t-s['mask_base']))

@lru_cache(maxsize=8)
def read(uid,physical,reviewed,refined):
 sc=RefinedSide(uid,physical,reviewed)
 seq=segments(uid,physical,reviewed,refined)
 sc.pm.update(center_curves(sc.xy,seq))
 return sc,seq

def key(row):
 return (row['episode_uid'],row['physical'],row['reviewed'],row['refined'])

def simplify(x,epsilon):
 # Ordered, open Douglas-Peucker with fixed endpoints. Preserve reversals.
 stack=[(0,len(x)-1)];indices={0,len(x)-1}
 while stack:
  a,b=stack.pop()
  if b-a<2:continue
  u=x[b]-x[a];d=x[a+1:b]-x[a]
  dist=norm(d-((d@u)/max(1e-10,float(u@u))).clip(0,1)[:,None]*u)
  j=int(np.argmax(dist))
  if dist[j]>epsilon:
   m=a+1+j;indices.add(m);stack.extend([(a,m),(m,b)])
 return np.array(sorted(indices))

def varied(sc,s,issue,epoch,options):
 # Stable for every window of this issued plan in an epoch. Do not expose
 # this seed, the step index, physical timing or dense supervision to the model.
 rng=np.random.default_rng([options['seed'],epoch,s['id'],*sc.uid.encode()])
 a=max(issue,s['lo']);b=s['hi']
 if s['kind']=='EEF':p=sc.xy[s['arm']][a:b+1]
 else:
  k=s['sid']+'_curve_';o=int(sc.pm[k+'start'])
  p=sc.pm[k+'dense'][a-o:b-o+1]
  if not np.all(sc.pm[k+'valid'][a-o:b-o+1]):return
 p=p.astype('f').copy()
 low,high=options['rdp_range'];eps=rng.uniform(low,high)
 # Use a smooth transverse warp with a zero displacement at both endpoints.
 length=np.r_[0,np.cumsum(norm(np.diff(p,axis=0)))]
 if length[-1]<=1e-6:return
 d=p[-1]-p[0];perp=np.array([-d[1],d[0]])/max(1.,norm(d))
 r=min(options['bend_px'],.05*length[-1])
 p[1:-1]+=rng.uniform(-r,r)*np.sin(np.pi*length[1:-1,None]/length[-1])*perp
 p[1:-1]=np.clip(p[1:-1],0,[319.99,255.99])
 return p[simplify(p,eps)]

def inputs(row,augmentation=None,epoch=0):
 sc,seq=read(*key(row))
 out=spatial(row,sc,seq)
 if not augmentation or not augmentation['enabled']:return out
 paths={}
 for i,items in enumerate(issued(row,seq)):
  for j,s in enumerate(items):
   x=varied(sc,s,row[arms[i]+'_issue'],epoch,augmentation)
   if x is not None:paths[i,j]=x
 if not paths:return out
 width=max(out['entity_paths'].shape[2],max(map(len,paths.values())))
 pad=width-out['entity_paths'].shape[2]
 pts=np.pad(out['entity_paths'],((0,0),(0,0),(0,pad),(0,0)))
 valid=np.pad(out['point_present'],((0,0),(0,0),(0,pad)))
 for (i,j),x in paths.items():
  pts[i,j]=0;valid[i,j]=False
  pts[i,j,:len(x)]=x;valid[i,j,:len(x)]=True
  out['entity_plans'][i,j,:32]=line(x)
 out.update(entity_paths=pts,point_present=valid)
 return out

@lru_cache(maxsize=36)
def state_reader(task):
  # Keep native state calibration, masks, language and tail handling unchanged.
  from copy import copy
  reader,lookup=task_reader(task)
  if reader._color_jitter is not None:raise ValueError("RGB augmentation requires online VAE")
  state=copy(reader)
  state._video_at=lambda handle,index: None
  return state,lookup

class RefinedDataset(DynamicDataset):
 def __init__(self,split='train',augment=None,preencoded=False):
  self.preencoded=preencoded
  super().__init__(split,MAN/'windows.parquet')
  self.augmentation=dict(C['augmentation'])
  if augment is not None:self.augmentation['enabled']=augment
  self.epoch=torch.zeros((),dtype=torch.long).share_memory_()
 def set_epoch(self,epoch):self.epoch.fill_(epoch)
 def __getitem__(self,index):
  row=self.table.slice(int(index),1).to_pylist()[0]
  reader,lookup=(state_reader if self.preencoded else task_reader)(row['task_name'])
  raw=reader._build_sample(lookup[row['episode_uid'].split('__')[-1]],row['t'])
  features=inputs(row,self.augmentation,int(self.epoch))
  sample={k:raw[k] for k in NATIVE}
  if self.preencoded:
   from robopilot.vae_cache import read_latent
   del sample['video'],sample['first_frame_image']
   sample['vae_latent']=read_latent(row['episode_uid'],row['t'])
  return {**sample,**{k:torch.from_numpy(x) for k,x in features.items()}}
TrainingRows=RefinedDataset
