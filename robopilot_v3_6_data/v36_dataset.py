from dynamic import *
from build import M,curve
from intent import GRASP_SOURCES,ATTACHED_SOURCES
PHYSICAL=O/"physical"
REVIEWED=PHYSICAL/"reviewed"
from functools import lru_cache
from entities import Sequence,line,config,cv2
from clean_objects import sequence,delta,local_mask
from entity_dataset import collate,NATIVE,task_reader
import torch,pyarrow as pa,pyarrow.compute as pc,pyarrow.parquet as pq

@lru_cache(maxsize=16)
def spec(uid,physical=False,reviewed=False):
 if reviewed:return load(REVIEWED/'annotations'/(uid+'.json'))['segments']
 if physical:return load(PHYSICAL/'annotations'/(uid+'.json'))['segments']
 return sequence(uid)

class CleanSide(Sequence):
 def __init__(self,uid,physical=False,reviewed=False):
  super().__init__(uid)
  self.local=delta(uid);self.pm.update(self.local)
  self.grasp={}
  if physical:
   with np.load(PHYSICAL/'annotations'/(uid+'.npz')) as z:self.grasp=dict(z)
  if reviewed:
   with np.load(REVIEWED/'annotations'/(uid+'.npz')) as z:self.grasp.update(z)
  self.pm.update(self.grasp)
 def mask(self,ef,t):
  k=ef+'_fg_'+str(t)
  if k in self.grasp:
   x,y=self.grasp[k]
   if not len(x):return None
   m=np.zeros((480,640),np.uint8);m[y,x]=255
   return m
  if ef+'_seen' in self.local:return local_mask(self.uid,ef,t,self.local)
  r=self.refs[ef]
  if (ef,t) not in self.patch and (not r['reference_mask'] or not 0<=t-r['reference_frame']<mask_length(str(self.base/r['reference_mask']))):return None
  return super().mask(ef,t)

@lru_cache(maxsize=8)
def side(uid,physical=False,reviewed=False):return CleanSide(uid,physical,reviewed)


def issued(row,sequence_override=None):
 uid=row['episode_uid'];t=row['t'];seq=sequence_override if sequence_override is not None else spec(uid,row.get('physical',False),row.get('reviewed',False))
 for a in arms:
  k=row[a+'_plan_id']
  if not k or row['quality'] in ('Conflict','NoGuidance'):
   yield [];continue
  s=seq[k-1]
  assert s['arm']==a and s['lo']<=row[a+'_issue']<=t<row[a+'_until']
  items=[s]
  if row[a+'_segments']==2:
   b=seq[s['next_id']-1]
   assert s['hi']==b['lo'] and s['unit']==b['unit'] and b['kind']=='OBJECT'
   items.append(b)
  yield items

def path(sc,s,t):
 l=max(t,s['lo']);h=s['hi'];a=s['arm']
 if s['kind']=='OBJECT':
  x,valid=curve(sc.pm,s);x=x[l-s['lo']:];valid=valid[l-s['lo']:]
 else:
  x=sc.xy[a][l:h+1];valid=sc.pv[a][l:h+1]
 assert valid[0] and valid[-1]
 ix=vertices(x);arc=np.r_[0.,np.cumsum(norm(np.diff(x.astype(float),axis=0)))]
 # Endpoint occupancy is based on the final contiguous region, not elapsed time.
 far=np.flatnonzero((norm(x-x[-1])>cfg['rdp_px'])|~valid.astype(bool))
 arrival=l+int(far[-1])+1 if len(far) else h
 return s,l,x[ix],ix,arc,valid,arrival
def remaining(p,f):
 s,l,x,ix,arc,valid,arrival=p
 if f>=arrival:return x[-1:],1.
 if f<=l:return x,0.
 i=f-l
 if not valid[i]:return None,0.
 j=np.searchsorted(ix,i,side='right')-1
 a,b=ix[j:j+2];u=(arc[i]-arc[a])/max(1e-10,arc[b]-arc[a])
 return np.vstack([x[j]+u*(x[j+1]-x[j]),x[j+1:]]),arc[i]/max(1e-10,arc[-1])
@lru_cache(maxsize=256)
def mask_length(filename):
 with np.load(filename) as z:return len(z['offsets'])-1
def intersects_head(x):
 xy=np.asarray(x)+.5
 if ((xy>=0)&(xy<[320,256])).all(axis=1).any():return True
 q=np.floor(xy*16).astype('i').tolist()
 return any(cv2.clipLine((0,0,5120,4096),u,v)[0] for u,v in zip(q,q[1:]))
def spatial(row,sc=None,sequence_override=None):
 uid,t=row['episode_uid'],row['t'];sc=sc if sc is not None else side(uid,row.get('physical',False),row.get('reviewed',False))
 seq=[[path(sc,s,row[a+'_issue']) for s in arm] for a,arm in zip(arms,issued(row,sequence_override))]
 k=max(1,*map(len,seq));n=max([1]+[len(p[2]) for arm in seq for p in arm])
 typ=np.zeros((2,k),np.int64);labels=np.zeros_like(typ)
 maps=np.zeros((2,k,48,40),'f');pts=np.zeros((2,k,n,2),'f')
 ok=np.zeros((2,k,n),bool);refs=np.zeros((2,k,256,320),'f')
 g=np.zeros((2,2,k+1,48,40),'f');v=np.zeros_like(g,bool)
 for i,arm in enumerate(seq):
  if not arm:continue
  a=arms[i]
  for j,(s,l,x,ix,arc,valid,arrival) in enumerate(arm):
   typ[i,j]=1 if s['kind']=='EEF' else 2
   pts[i,j,:len(x)]=x;ok[i,j,:len(x)]=True;maps[i,j,:32]=line(x)
   ef=s['reference']
   if ef and row[a+'_reference_present']:
    rf=s['reference_frame'] if s['source']=='grasp_center' else row[a+'_issue']
    assert s['ref_start']<=rf<=row[a+'_issue']<=t
    m=sc.segment_mask(s,rf) if s['source']=='grasp_center' else sc.mask(ef,rf)
    assert m is not None and m.any()
    refs[i,j]=cv2.resize(m.astype('f')/255,(320,256),interpolation=cv2.INTER_AREA)
    labels[i,j]=sc.labels[ef]
  for b,h in enumerate(cfg['anchors']):
   f=t+h
   if f>=sc.n:continue
   # A long support is outside the retired instruction, including its active slot.
   if row.get(a+'_hold_cut',False) and f>=row[a+'_until']:continue
   # Query only this instruction. Retired spatial goals have no path loss.
   retired=f>max(row[a+'_goal'],row[a+'_until']-1)
   obj=None
   for j,p in enumerate(arm):
    s=p[0];x,u=remaining(p,f)
    if s['kind']=='OBJECT' and s['lo']<=f:obj=(s,x is not None and (s['source'] not in ATTACHED_SOURCES or f<=s['hi']))
    if x is not None and not retired:
     # CF may carry true beyond-frame waypoints. A suffix entirely outside
     # the image has no raster target. Its endpoints still condition the encoder.
     if s.get('extended_projection',False) and not intersects_head(x):continue
     v[b,i,j,:32]=True;g[b,i,j,:32]=line(x,offset=u)
   if obj:
    if not obj[1]:continue
    # Released objects can outlive their published mask stream. No TCP substitution.
    item=obj[0]
    m=sc.segment_mask(item,f) if item['source']=='grasp_center' else sc.mask(item['reference'],f)
    if m is not None and m.any():
     v[b,i,-1,:32]=True;g[b,i,-1,:32]=cv2.resize(m.astype('f')/255,(40,32),interpolation=cv2.INTER_AREA)
   elif getattr(sc,'visible',sc.pv)[a][f]:
    v[b,i,-1,:32]=True;g[b,i,-1,:32]=line([sc.xy[a][f]],sigma=config['active_sigma'])
 return dict(entity_plans=maps,entity_paths=pts,point_present=ok,entity_types=typ,entity_present=typ>0,
             plan_present=typ.any(1),reference_entities=refs,reference_present=labels>0,reference_ids=labels,
             future_gpm_target=g,future_gpm_valid=v)

class DynamicDataset(torch.utils.data.Dataset):
 def __init__(self,split='train',manifest=M/'windows.parquet'):
  table=pq.read_table(manifest)
  self.table=table.filter(pc.is_in(table['episode_uid'],value_set=pa.array(load(V/'manifests/split_manifest.json')[split],type=pa.string())))
 def __len__(self):return len(self.table)
 def __getitem__(self,index):
  row=self.table.slice(int(index),1).to_pylist()[0]
  ds,lookup=task_reader(row['task_name'])
  raw=ds._build_sample(lookup[row['episode_uid'].split('__')[-1]],row['t'])
  return {**{k:raw[k] for k in NATIVE},**{k:torch.from_numpy(x) for k,x in spatial(row).items()}}


class PhysicalDataset(DynamicDataset):
 def __init__(self,split='train'):
  super().__init__(split,PHYSICAL/'manifests/windows.parquet')


class ReviewedDataset(DynamicDataset):
 def __init__(self,split='train'):
  super().__init__(split,REVIEWED/'manifests/windows.parquet')
