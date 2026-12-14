"""Rebuild the affected per-arm schedules without copying video or existing masks."""
from measure import *
from build import write,curve,mask_index,sequence
from intent import classify
from v36_dataset import CleanSide
from collections import ChainMap
from copy import deepcopy
import pyarrow.parquet as pq,pyarrow as pa

ANN=ROOT37/'annotations'
MAN=ROOT37/'manifests'
REPORT=ROOT37/'reports'
def early_mask(ep,sc,prev,seg,raw):
 # Reuse an existing V3.6 reference only if the released mask stream confirms
 # this instance at the original approach issue. Never transplant a later mask.
 ef=seg['reference'];t=prev['lo'];a=prev['hi'];b=seg['lo']
 if (prev['reference']!=ef or t<prev['ref_start'] or seg['reference_frame']<0 or
     not a<=seg['close']<=b or b-a>=cfg['support_rest']):return False
 xy,xyz,g,pv=raw[seg['arm']]
 if not pv[t:b+1].all() or motion(xyz[a:b+1]).any() or g[t]<cfg['grip_band']:return False
 if norm(xy[a:b+1]-xy[a]).max()>cfg['rdp_px']:return False
 if norm(np.ptp(xy[t:a+1],axis=0))<cfg['min_path_px']:return False
 uid=ep['episode_uid']
 q=next(v for v in load(A/uid/'arm_object_associations.json') if v['effect_id']==ef)
 origin=q['candidate'][0];i=t-origin
 if i<0:return False
 old=sc.mask(ef,t)
 if old is None or not old.any():return False
 j=load(ep['annotation_path'])
 box=next(c for c in candidates(j) if c['effect']==ef)
 with np.load(A/uid/'object_tracks.npz') as tr:
  gen=tr[ef+'_point_generation']
  legal=tr[ef+'_mask_validity'].astype(bool)&legal_frames(j,q,origin,len(gen),gen)&box['ok'][origin:q['candidate'][1]+1]
  stream=MaskStream(uid,ef,origin,legal,tr[ef+'_tracking_confidence'],gen,tr[ef+'_point_visibility'].astype(bool),
                    tr[ef+'_point_tracks'],box,(xy+.5)*[2,1.875]-.5,seg['close'],b,seg['hi'])
  m=stream.mask(t);r=stream.mask(seg['reference_frame'])
  if m is None or r is None:return False
  if (old[m[1],m[0]]>0).mean()<.75:return False
  if norm(m.T-stream.tcp[seg['close']]).min()>C['contact_px']:return False
  with h5py.File(ep['episode_path']) as video:
   def get(f,mask):return color(cv2.imdecode(np.frombuffer(video['vision/cam_head/colors'][f],np.uint8),1),mask)
   return compatible(get(t,m),get(seg['reference_frame'],r))

def patch_segments(base,changes,raw,ep,sc):
 out=[];new=[]
 for s in base:
  r=changes.get(str(s['id']))
  if not r:out.append(s);continue
  assert eligible(s)
  xy,xyz,g,pv=raw[s['arm']];cursor=s['lo'];pieces=[]
  def edge(a,b):
   # Retain actual movement outside the grip. No stationary synthetic commands.
   if b>a and motion(xyz[a:b+1]).any():
    pieces.append(dict(s,lo=a,hi=b,sid='edge_%d_%d'%(s['id'],a),id='edge_%d_%d'%(s['id'],a)))
  for e in sorted(r,key=lambda x:x['lo']):
   a,b=e['lo'],e['hi'];assert cursor<=a<b<=s['hi']
   edge(cursor,a)
   key='center_%d_%d'%(s['id'],a)
   assert pv[a:b+1].all() and (g[a:b+1]<cfg['grip_band']).all()
   z=dict(s,**e)
   z.update(source='grasp_center',kind='OBJECT',role='object',reference=e['effect'],ref_start=e['reference_frame'],
            id=key,sid=key,uncertain=True,confidence=min(.8,s['confidence']),previous_id=s['id'])
   cursor=b;pieces.append(z);new.append(z)
  edge(cursor,s['hi'])
  for u in pieces[1:]:u.pop('original_contact',None)
  out.extend(pieces)
 # Pair only a truly contiguous approach when the object is identifiable at its issue.
 # A later observation cannot be used to create an earlier EEF->OBJECT condition.
 for arm in arms:
  group=sorted([s for s in out if s['arm']==arm],key=lambda s:s['lo'])
  for s,v in zip(group,group[1:]):
   assert s['hi']<=v['lo']
   if (v['source']=='grasp_center' and s['role']=='approach' and s['kind']=='EEF' and not s['next_id']
       and s['unit']==v['unit'] and early_mask(ep,sc,s,v,raw)):
    # Keep the actual stationary frames between approach and measured transport.
    s.update(next_id=v['id'],hi=v['lo'],reference='',ref_start=-1)
    v.update(reference_frame=s['lo'],ref_start=s['lo'],paired=True)
 remap={s['id']:i for i,s in enumerate(out,1)}
 assert len(remap)==len(out)
 for s in out:
  s['id']=remap[s['id']]
  if s['next_id']:s['next_id']=remap[s['next_id']]
 return out,new

def center_curves(raw,seq):
 data={}
 for s in seq:
  if s['source']!='grasp_center':continue
  key=s['sid']+'_curve_';a,b=s['lo'],s['hi'];xy=raw[s['arm']]
  data[key+'start']=a;data[key+'dense']=xy[a:b+1];data[key+'valid']=np.ones(b-a+1,bool)
 return data

def convert(ep):
 uid=ep['episode_uid'];n=ep['episode_length'];task=ep['task_name']
 status=load(STATE/(uid+'.json'))
 if not status['changes']:return uid,None,[]
 phy,rev=ep['physical'],ep['reviewed']
 base=deepcopy(spec(uid,phy,rev));raw=record(uid)
 sc=CleanSide(uid,phy,rev)
 seq,new=patch_segments(base,status['changes'],raw,ep,sc)
 # Original effects can have no issued mask; V3.7 uses its own observed frames.
 masks=mask_index(uid,n,sequence(uid))
 for k,arr in sc.grasp.items():
  if '_fg_' in k:
   ef,t=k.split('_fg_');masks.setdefault(ef,np.zeros(n,bool))[int(t)]=bool(arr.size)
 pm=ChainMap(center_curves(sc.xy,new),sc.pm)
 belt=load(ep['annotation_path']) if task=='match_and_pick_from_conveyor' else None
 w,m=classify(uid,task,n,raw,seq,pm,masks,belt,curve)
 assoc=load(A/uid/'arm_object_associations.json');offsets={v['effect_id']:v['candidate'][0] for v in assoc}
 logs=[]
 for s in new:
  k=s['arm']+'_';s['mask_base']=offsets[s['effect']]
  ids=w[k+'plan_id'].to_numpy()
  keep=(ids==s['id'])
  for z in seq:
   if z['next_id']==s['id']:keep|=(ids==z['id'])&(w[k+'segments'].to_numpy()==2)
  ts=np.flatnonzero(keep);f=ts[:,None]+np.array(cfg['anchors'])
  live=(f>=s['lo'])&(f<=s['hi']);obs=np.isin(f,s['mask_frames'])
  logs.append(dict(uid=uid,task=task,**{k:s[k] for k in ['arm','previous_id','id','sid','reference','reference_frame','lo','hi','close','last']},
                   paired=s.get('paired',False),issued=len(ts),moving=int(keep[s['lo']:s['hi']].sum()),active_targets=int(live.sum()),
                   masked_targets=int((live&obs).sum()),prior_source=base[s['previous_id']-1]['source']))
 save(ANN/(uid+'.json'),dict(segments=seq))
 return uid,(w,m,[dict(episode_uid=uid,task_name=task,**s) for s in seq]),logs

def build():
 for d in (ANN,MAN,REPORT):d.mkdir(exist_ok=True)
 todo=jobs();updates={};logs=[];counts=[]
 if '--pilot' in sys.argv:
  todo=[e for e in todo if (e['task_name'],int(e['episode_uid'][-7:])) in PILOT]
 with ProcessPoolExecutor(2) as pool:
  for uid,result,events in pool.map(convert,todo,chunksize=4):
   if result:updates[uid]=result
   logs.extend(events)
   d=load(STATE/(uid+'.json'))
   counts.append(dict(uid=uid,status=d['status'],cycles=len(d['events']),added_segments=len(events),issued=sum(s['issued'] for s in events)))
 events=pd.DataFrame(logs)
 print(len(updates),len(events),events.issued.sum(),flush=True)
 if '--pilot' in sys.argv:
  print(events.groupby('task').issued.agg(['sum','size']));return
 for i,key in enumerate(('windows','sampling_metadata','segments')):
  old=pq.read_table(BASE/(key+'.parquet'))
  uids=old['episode_uid'].to_numpy()
  edges=np.r_[0,np.flatnonzero(uids[1:]!=uids[:-1])+1,len(uids)]
  items=[]
  if i==2:
   for field in ('reference_frame','previous_id','close','last'):
    old=old.append_column(field,pa.nulls(len(old),pa.int64()))
  for l,h in zip(edges,edges[1:]):
   uid=uids[l];t=old.slice(int(l),int(h-l))
   if uid in updates:
    z=updates[uid][i]
    if i==2:t=pa.Table.from_pylist(z,schema=old.schema)
    else:
     if i==0:
      for c in ('physical','reviewed'):z=z.append_column(c,t[c])
     t=z.select(old.column_names)
   if i==0:t=t.append_column('refined',pa.array(np.full(len(t),uid in updates)))
   items.append(t)
  out=pa.concat_tables(items)
  if i<2:assert all(out[k].equals(old[k]) for k in ('episode_uid','t'))
  write(MAN,key,out.combine_chunks())
 for name in ('episodes.parquet','split_manifest.json','robodojo_normalization_stats.npy'):
  if not (MAN/name).exists():(MAN/name).symlink_to('../../robopilot_v3_6_data/physical/reviewed/manifests/'+name)
 events.to_csv(REPORT/'segments.csv',index=False)
 pd.DataFrame(counts).to_csv(REPORT/'episodes.csv',index=False)
 from hold37 import apply
 apply(fresh=True)
if __name__=='__main__':build()
