from grasp37 import *
from dynamic import record
from build import save
from v36_dataset import spec,REVIEWED
import pandas as pd, h5py,sys
from concurrent.futures import ProcessPoolExecutor

STATE=ROOT37/'state'
BASE=REVIEWED/'manifests'
PILOT=[('fill_pen_holder',0),('fasten_screws',2),('deposit_coin',1),('build_tower',4),
       ('pour_liquid_into_cup',1),('organize_table',12),('deposit_coin',0),
       ('fill_pen_holder',35),('play_stacking_toy',17),('stack_blocks',2)]
def jobs():
 w=pd.read_parquet(BASE/'windows.parquet',columns=['episode_uid','physical','reviewed']).drop_duplicates()
 eps=pd.read_parquet(BASE/'episodes.parquet',columns=['episode_uid','episode_path','annotation_path','task_name','episode_length'])
 return eps.merge(w,on='episode_uid',validate='one_to_one').to_dict('records')

def color(rgb,m):
 # Coarse chromaticity plus luminance; low-saturation items remain represented.
 px=rgb[m[1],m[0]].astype('f')
 avg=px.mean(1)
 uv=px/(px.sum(1,keepdims=True)+1)
 hist=np.bincount((uv[:,0]*8).astype(int)*8+(uv[:,1]*8).astype(int),minlength=64)
 return hist/hist.sum(),float(np.median(avg))
def compatible(a,b):
 # Discard appearance switches from mask supervision only, never recolor or impute.
 return np.minimum(a[0],b[0]).sum()>=.45 and abs(a[1]-b[1])<=75

def masks(q,video,frames,ref,lo,hi):
 def appearance(t,m):
  if t not in frames:frames[t]=cv2.imdecode(np.frombuffer(video['vision/cam_head/colors'][t],np.uint8),1)
  return color(frames[t],m)
 good=[];dropped=0
 # Without a trustworthy reference there is no appearance comparison.
 if ref<0:return (None,0) if q.suspect else ([],0)
 refmask=q.mask(ref);signature=appearance(ref,refmask)
 # A divergent cluster on the fingers/background is not evidence of slip.
 # If the identified part itself separates, do not issue the proxy.
 for t in q.suspect:
  m=q.read(t,contact=False)
  if m is not None and compatible(signature,appearance(t,m)):return None,0
 for t in range(lo,hi+1):
  m=q.mask(t)
  if m is None:continue
  if .12*refmask.shape[1]<=m.shape[1]<=2.5*refmask.shape[1] and compatible(signature,appearance(t,m)):good.append(t)
  else:dropped+=1
 return good,dropped
def one(ep):
 uid=ep['episode_uid'];task=ep['task_name']
 dest=STATE/(uid+'.json')
 if dest.exists() and '--refresh' not in sys.argv:return
 logs=[];changes={}
 if task not in RIGID:
  save(dest,dict(status='special_policy',events=[],changes={}));return
 seq=spec(uid,ep['physical'],ep['reviewed'])
 if not any(eligible(s) for s in seq):
  save(dest,dict(status='no_carry_eef',events=[],changes={}));return
 data=record(uid);assoc=load(A/uid/'arm_object_associations.json')
 j=load(ep['annotation_path']);boxes={c['effect']:c for c in candidates(j)}
 frames={}
 with np.load(A/uid/'object_tracks.npz') as tr,h5py.File(ep['episode_path'],'r') as video:
  for arm,close,last,l,h,group in cycles(task,seq,data):
   log=dict(arm=arm,close=close,last=last,lo=l,hi=h,original_ids=[s['id'] for s in group])
   logs.append(log)
   q=evidence(ep,seq,data,tr,j,assoc,boxes,arm,close,last,l,h,group,log)
   if isinstance(q,str):log['reason']=q;continue
   pieces=[]
   xy,xyz,g,pv=data[arm]
   for s in group:
    a,b=max(s['lo'],l),min(s['hi'],h)
    if b<=a or norm(np.ptp(xy[a:b+1],axis=0))<cfg['min_path_px']:continue
    if not ((xy[a:b+1]>=0)&(xy[a:b+1]<[320,256])).all():continue
    pieces.append((s,a,b))
   if not pieces:log['reason']='tiny_overlap';continue
   ref=q.reference(l)
   # Landmarks on the original object stream are never taken from a later frame.
   good,bad=masks(q,video,frames,ref,l,h)
   if good is None:log['reason']='observed_separation';continue
   log.update(reference=ref,valid_masks=len(good),appearance_rejections=bad,reason='accepted',segments=len(pieces))
   for s,a,b in pieces:
    changes.setdefault(s['id'],[]).append(dict(lo=a,hi=b,effect=q.ef,reference_frame=ref,
      mask_frames=[t for t in good if a<=t<=b],close=close,last=last,cycle_start=l,cycle_end=h))
 save(dest,dict(status='checked',events=logs,changes=changes))
if __name__=='__main__':
 STATE.mkdir(exist_ok=True)
 todo=jobs()
 if '--pilot' in sys.argv:todo=[e for e in todo if (e['task_name'],int(e['episode_uid'][-7:])) in PILOT]
 with ProcessPoolExecutor(2) as pool:list(pool.map(one,todo,chunksize=4))
 df=pd.DataFrame([dict(uid=e['episode_uid'],task=e['task_name'],**s) for e in todo for s in load(STATE/(e['episode_uid']+'.json'))['events']])
 print(df.reason.value_counts(),flush=True)
 if '--pilot' in sys.argv:print(df[['task','arm','lo','hi','effect','reference','valid_masks','appearance_rejections','reason']].head(30).to_string(index=False))
 else:df.to_csv(ROOT37/'reports/grasp_decisions.csv',index=False)
