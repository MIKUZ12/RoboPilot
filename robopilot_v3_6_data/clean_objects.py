"""Recover measured object motion without replacing the immutable upstream tracks."""
from dynamic import *
import h5py,cv2
from scipy.ndimage import gaussian_filter1d
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
cv2.setNumThreads(1)
C=O/'clean'

def sequence(uid):
 p=C/(uid+'.json')
 return load(p)['segments'] if p.exists() else load(O/'annotations'/(uid+'.json'))

def delta(uid):
 p=C/(uid+'.npz')
 if not p.exists():return {}
 with np.load(p) as z:return dict(z)

def issue_mask(uid,ef,t,start):
 with np.load(A/uid/'object_masks'/(ef+'.npz')) as z:
  i=t-start
  if i<0 or i+1>=len(z['offsets']):return
  a,b=z['offsets'][i:i+2]
  if a<b:return cv2.imdecode(z['png'][a:b],0)

def local_mask(uid,ef,t,d):
 k=t-int(d[ef+'_base'])
 if not 0<=k<len(d[ef+'_seen']) or not d[ef+'_seen'][k]:return
 if ef+'_crops' in d:
  x,y=d[ef+'_origin'][k];m=np.zeros((480,640),'u1')
  crop=d[ef+'_crops'][k];roi=m[y:y+32,x:x+32];roi[:]=crop[:roi.shape[0],:roi.shape[1]]
  return m
 return issue_mask(uid,ef,t,int(d[ef+'_base']))

def legal_frames(j,info,lo,n,gen):
 # A backfilled box may contaminate propagated masks until the next real keyframe.
 bad=np.zeros(n,bool)
 for r in j.get('temporal_bbox_repairs',[]):
  for e in r.get('edits',[]):
   if e['object_id']!=info['object_id']:continue
   i=max(0,e['start']-lo);k=min(n,e['reference_frame']-lo)
   if i>=k:continue
   bad[i:k]=True
   while k<n and (gen[k]<0 or gen[k]==gen[k-1]):bad[k]=True;k+=1
 return ~bad

def appearance(rgb,mask):
 # Normalized colour distribution from foreground pixels, excluding specular highlights.
 pix=rgb[mask>0].astype(float)
 if len(pix)<15:return
 m=pix.mean(axis=1)
 uv=pix/(pix.sum(1,keepdims=True)+1)
 bins=(uv[:,0]*10).astype(int)*10+(uv[:,1]*10).astype(int)
 h=np.bincount(bins, minlength=100).astype(float)
 return h/h.sum(),np.median(m)

def inspect_track(x,seen,tcp,grip,tip):
 # Compare motion in raw head pixels. Missing labels are never used as observations.
 if len(x)<5:return 'short_event'
 if not seen[0] or not seen[-1]:return 'endpoint_hidden'
 if max((j-i+1 for i,j in runs(~seen)),default=0)>4 or seen.mean()<.85:return 'gap'
 if np.mean(grip<cfg['grip_band'])<.8:return 'no_grip'
 if not np.isfinite(tcp).all():return 'projection'
 ix=np.flatnonzero(seen)
 if norm(x[ix]-x[0]).max()<8:return 'small_motion'
 if norm(x[-1]-x[0])<5:return 'no_direction'
 if norm(np.diff(x[ix],axis=0)).max()>40:return 'jump'
 # Position outliers and jumps across short occlusions must agree with the measured hand.
 rel=x[ix]-tcp[ix]
 if norm(np.diff(rel,axis=0)).max()>(14 if tip else 22):return 'relative_jump'
 if tip:
  if not np.all((norm(rel)>=24)&(norm(rel)<=142)):return 'tip_length'
  if norm(rel-np.median(rel,axis=0)).max()>18:return 'shaft_drift'
 else:
  if np.median(norm(rel))>78 or norm(rel-np.median(rel,axis=0)).max()>45:return 'drift'
 v,w=[np.diff(gaussian_filter1d(y.astype(float),1,axis=0),axis=0) for y in (x[ix],tcp[ix])]
 m=(norm(v)>.45)&(norm(w)>.4)
 sim=(v*w).sum(1)/np.maximum(1e-5,norm(v)*norm(w))
 if m.sum()<3 or (sim[m]>.45).mean()<.65 or (sim[m]>.45).sum()<3:return 'weak_co_motion'
 return ''

def recover(ep):
 uid=ep['episode_uid'];task=ep['task_name'];base=load(O/'annotations'/(uid+'.json'))
 d=A/uid;assocs=load(d/'arm_object_associations.json');refs=load(d/'object_references.json')
 existing={s['reference'] for s in base if s['kind']=='OBJECT'}
 reasons=Counter();events=[];pm={};seq=[dict(s) for s in base]
 tip=task=='play_Xylophone'
 raw=record(uid)
 j=load(ep['annotation_path'])
 tf=O/'state/tip'/(uid+'.npz')
 if tip:
  with np.load(tf) as z:tips=dict(z)
 rgb={}
 with np.load(d/'object_tracks.npz') as tracks,h5py.File(ep['episode_path']) as video:
  def frame(t):
   if t not in rgb:rgb[t]=cv2.imdecode(np.frombuffer(video['vision/cam_head/colors'][t],np.uint8),1)
   return rgb[t]
  for assoc in assocs:
   ef=assoc['effect_id'];lo,hi=assoc['candidate'];info=refs[ef]
   if ef in existing:reasons['existing_object']+=1;continue
   if task=='fold_clothes':reasons['no_verified_local_fabric_point']+=1;continue
   if task=='press_by_number':reasons['depth_press_no_planar_target']+=1;continue
   if task=='match_and_pick_from_conveyor' and not any(s['role']=='lift_hold' for s in base):
    reasons['lift_end_unobserved']+=1;continue
   if tip and ef+'_xy' not in tips:reasons['no_tip_cycle']+=1;continue
   candidates=[]
   for arm in arms:
    q=assoc['arms'].get(arm,{})
    if not q.get('source_hint'):continue
    if not tip and (not q.get('closed') or 'start' not in q or q['agreement']<.45):continue
    begin,finish=(lo,hi) if tip else (q['start'],q['end'])
    if task=='fasten_screws' and finish-begin>=5 and not any(s['arm']==arm and s['lo']<finish and s['hi']>begin for s in seq):
     # Previously unindexed screw transfers only, using the original grip boundaries.
     times=np.flatnonzero(motion(raw[arm][1][begin:finish+1]))
     if len(times):
      a=begin+int(times[0]);b=begin+int(times[-1])+1
      candidates.append((dict(id=len(seq)+1,arm=arm,kind='EEF',unit=arm+'_'+ef,role='transfer',source='transfer',sid='',pid='',lo=a,hi=b,reference='',ref_start=-1,next_id=0,confidence=.72,uncertain=True),True))
    for s in seq:
     if s['arm']!=arm or s['kind']!='EEF' or s['next_id'] or s['reference'] not in ('',ef):continue
     if tip:
      if s['role'] not in ['strike_down','strike_up','gripped_motion']:continue
     elif s['role'] not in ['carry','gripped_motion','turn_with_translation','lift_hold']:continue
     if begin<=s['lo']<s['hi']<=min(hi,finish+1):candidates.append((s,False))
   if not candidates:reasons['no_aligned_physical_segment']+=1;continue
   if tip:
    tr=tips[ef+'_xy'];valid=np.isfinite(tr).all(1)
   else:
    tr=tracks[ef+'_representative_track'];gen=tracks[ef+'_point_generation']
    valid=tracks[ef+'_mask_validity'].astype(bool)&legal_frames(j,info,lo,len(tr),gen)&np.isfinite(tr).all(1)
   for s,extra in candidates:
    a,b,arm=s['lo'],s['hi'],s['arm'];i,k=a-lo,b-lo+1
    if s['kind']!='EEF' or any(t['arm']!=arm and t['kind']=='OBJECT' and t['reference']==ef and a<t['hi'] and b>t['lo'] for t in seq):
     reasons['overlapping_actor']+=1;continue
    p=tr[i:k];ok=valid[i:k]
    if len(p)!=b-a+1:reasons['source_length']+=1;continue
    xy,xyz,g,pv=raw[arm];tcp=(xy[a:b+1]+.5)*[2.,1.875]-.5
    err=inspect_track(p,ok,tcp,g[a:b+1],tip)
    if err:reasons[err]+=1;continue
    if not pv[a:b+1].all():reasons['projection']+=1;continue
    if not tip:
     # Check the same object's appearance at start, middle, and end, including any reseeds.
     inds=np.flatnonzero(ok);anchor=None
     seeds=inds[1:][np.diff(gen[i:k][inds])!=0]
     for rel in np.unique(np.r_[inds[np.linspace(0,len(inds)-1,5).round().astype(int)],seeds]):
      t=int(a+rel);mask=issue_mask(uid,ef,t,lo)
      if mask is None:err='mask_missing';break
      y,x=np.nonzero(mask)
      if len(x)<15 or np.min((x-p[rel,0])**2+(y-p[rel,1])**2)>12**2:err='off_mask';break
      if np.min((x-tcp[rel,0])**2+(y-tcp[rel,1])**2)>18**2:err='off_grip';break
      desc=appearance(frame(t),mask)
      if anchor is None:anchor=desc
      if np.sqrt(anchor[0]*desc[0]).sum()<.55 or abs(desc[1]-anchor[1])>100:err='appearance';break
     if err:reasons[err]+=1;continue
    visible=np.flatnonzero(ok)
    dense=np.column_stack([np.interp(np.arange(len(p)),visible,axis[visible]) for axis in p.T])
    dense=((dense+.5)*[.5,256/480]-.5).astype('f')
    if norm(np.ptp(dense,axis=0))<cfg['min_path_px'] or (dense<0).any() or (dense>=[320,256]).any():reasons['canvas'];continue
    if extra:seq.append(s)
    sid='clean_'+arm+'_'+str(s['id']);prefix=sid+'_curve_'
    # A stationary hold may continue beyond the moving segment. Retain measured positions.
    extra_xy=((tr[k:]+.5)*[.5,256/480]-.5).astype('f')
    pm[prefix+'start']=np.int32(a);pm[prefix+'dense']=np.vstack([dense,extra_xy]);pm[prefix+'valid']=valid[i:]
    pm[ef+'_base']=np.int32(lo);pm[ef+'_seen']=valid
    if tip:
     for key in ['crops','origin']:pm[ef+'_'+key]=tips[ef+'_'+key]
    s.update(sid=sid,reference=ef,ref_start=a,kind='OBJECT',role='object',source='mallet_tip' if tip else 'verified_track',uncertain=True,confidence=min(.80,s['confidence']))
    events.append(dict(uid=uid,task=task,arm=arm,lo=a,hi=b,id=s['id'],effect=ef,object_id=info['object_id'],point=s['source'],new_interval=extra,observed=int(ok.sum()),frames=len(ok),span_px=round(float(norm(np.ptp(dense,axis=0))),2)))
 if events:
  with (C/(uid+'.tmp')).open('wb') as f:np.savez_compressed(f,**pm)
  (C/(uid+'.tmp')).replace(C/(uid+'.npz'))
  tmp=C/(uid+'.tmp');tmp.write_text(json.dumps(dict(segments=seq,events=events)));tmp.replace(C/(uid+'.json'))
 else:
  for suffix in ['.json','.npz']:(C/(uid+suffix)).unlink(missing_ok=True)
 return events,dict(uid=uid,task=task,recovered=len(events),**reasons)
if __name__=='__main__':
 C.mkdir(exist_ok=True)
 import pandas as pd
 eps=pq.read_table(V/'manifests/episodes.parquet',columns=['episode_uid','task_name','episode_path','annotation_path']).to_pylist()
 if len(sys.argv)>1:eps=[e for e in eps if e['episode_uid'] in sys.argv or e['task_name'] in sys.argv]
 with ProcessPoolExecutor(2) as pool:result=list(pool.map(recover,eps,chunksize=3))
 ev=pd.DataFrame([x for rows,_ in result for x in rows]);stat=pd.DataFrame([s for _,s in result]).fillna(0)
 print(stat.groupby('task').recovered.sum(),flush=True)
 if not len(eps):raise ValueError('No matching episodes')
 for name,data in [('recovered_objects',ev),('recovery_diagnostics',stat)]:
  target=O/'reports'/(name+'.csv')
  if len(sys.argv)>1:
   if not target.exists():continue
   prev=pd.read_csv(target)
   data=pd.concat([prev[~prev.uid.isin(stat.uid)],data],ignore_index=True).fillna(0)
  tmp=target.with_suffix('.tmp')
  data.sort_values('uid',kind='stable').to_csv(tmp,index=False);tmp.replace(target)
