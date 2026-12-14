"""Fit a gripper-local point to observations of the same rigid grasp. Offline only."""
from build import *
from clean_objects import issue_mask,legal_frames
from scipy.spatial.transform import Rotation
import cv2,h5py
cv2.setNumThreads(1)
P=O/'physical'
OUT=P/'annotations'
TASKS=['deposit_coin','fasten_screws','stack_blocks','swap_blocks','build_tower','fill_egg_holder','play_tic_tac_toe','cover_blocks','play_stacking_toy','insert_tubes','arrange_largest_number','classify_objects','sort_nesting_dolls_by_size','pack_objects_into_box','fill_pen_holder','stack_bowls','put_bottles_into_dustbin','hang_mugs','imitate_sorting_sequence','make_kong','insert_key','organize_table','plug_in_charger','make_toast','store_laptop_and_headphones','dlc']
def groups(seq,arm):
 # Never merge independent operations or bridge a gap, including the handover.
 last=[]
 for s in sorted([s for s in seq if s['arm']==arm],key=lambda s:s['lo']):
  if s['role'] not in ('carry','gripped_motion','turn_with_translation','lift_hold') and s['source']!='verified_track':continue
  if last and (last[-1]['hi']!=s['lo'] or last[-1]['unit']!=s['unit']):
   yield last;last=[]
  last.append(s)
 if last:yield last

def projectors(z,f,arm,sl):
 # P_t [offset in the wrist frame; 1] gives homogeneous projected head coordinates.
 K=z['intrinsic'];W=np.diag([1.,-1.,-1.,1.])@np.linalg.inv(z['extrinsic'][sl])
 R=Rotation.from_quat(f['state/'+arm+'_ee_poses'][sl][:,[4,5,6,3]]).as_matrix()
 tcp=z[arm+'_tcp_3d'][sl]
 return K@np.concatenate([W[:,:3,:3]@R,W[:,:3,:3]@tcp[:,:,None]+W[:,:3,3:]],axis=2)

def predict(H,d):
 x=H@np.r_[d,1.]
 return x[:,:2]/x[:,2:]

def fit(H,xy):
 # A weak prior limits poorly constrained depth. Check on held-out observations.
 A=H[:,:2]-xy[:,:,None]*H[:,2:];w=np.ones(len(xy))
 for _ in range(4):
  B=(A*np.sqrt(w)[:,None,None]).reshape(-1,4)
  d=np.linalg.solve(B[:,:3].T@B[:,:3]+np.eye(3)*35**2,-B[:,:3].T@B[:,3])
  w=np.minimum(1,3/np.maximum(norm(predict(H,d)-xy),.01))
 return d

def signature(im,mask,task):
 hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
 h,s,v=hsv[mask>0].astype(float).T
 if len(h)<15:return
 if task=='deposit_coin':
  # Dark table and coin have similar hue. Only a saturated gold seed is usable.
  ok=(h>=3)&(h<28)&(s>=150)&(v>75)
  if ok.mean()>=.45:return ('gold',float(np.median(h[ok])),float(np.median(s[ok])))
  return
 if (v>130).mean()>.45 and ((s<64)&(v>145)).mean()>.45:return ('white',0.,0.)
 vivid=(s>115)&(v>65)
 if vivid.mean()<.40:return
 u=np.mean(np.exp(1j*h[vivid]*np.pi/90))
 if abs(u)<.88:return
 hue=np.angle(u)*90/np.pi%180
 if 4<hue<18:return
 return ('color',hue,float(np.median(s[vivid])))

def component(im,point,prompt,sig,area,tcp,nut_radius):
 # Re-segment locally using the measured foreground colour; no box-centre label.
 mode,hue,sat=sig
 radius=int(np.clip(2*np.sqrt(area),18,55))
 x,y=np.maximum(np.rint(point).astype(int)-radius,0);X,Y=np.minimum(np.rint(point).astype(int)+radius+1,[640,480])
 if mode=='gold':
  if prompt is None:return
  l,t,r,b=prompt
  x,y,X,Y=max(l,x),max(t,y),min(r,X),min(b,Y)
 if X<=x or Y<=y:return
 h,s,v=cv2.split(cv2.cvtColor(im[y:Y,x:X],cv2.COLOR_RGB2HSV).astype('float32'))
 if mode=='white':sel=(v>150)&(s<65)
 else:
  dh=abs((h-hue+90)%180-90)
  if mode=='gold':sel=(dh<7)&(s>max(145,sat*.69))&(v>72)
  else:
   red=min(hue,180-hue)<4
   sel=(dh<(5 if red else 9))&(s>max(110,sat*.54))&(v>(95 if red else 65))
 if nut_radius:
  # A same-coloured bolt joins the nut in the image. Exclude pixels beyond
  # the physical extent of the lifted nut measured on its first observation.
  yy,xx=np.ogrid[y:Y,x:X]
  sel&=(xx-point[0])**2+(yy-point[1])**2<=nut_radius**2
 count,lab,stats,centers=cv2.connectedComponentsWithStats(sel.astype('uint8'))
 hits=[]
 for i in range(1,count):
  size=stats[i,-1]
  if size<max(15,area*.14) or size>area*2.7:continue
  p=centers[i]+[x,y];dist=norm(p-point)
  if dist>min(15,5+np.sqrt(area)*.53):continue
  ry,rx=np.where(lab==i)
  if np.min((rx+x-tcp[0])**2+(ry+y-tcp[1])**2)>18**2:continue
  if mode=='gold' and size>.93*(X-x)*(Y-y):continue
  if np.ptp(rx)>3.5*np.sqrt(area) or np.ptp(ry)>3.5*np.sqrt(area):continue
  hits.append((dist,p,rx+x,ry+y))
 if not hits:return
 hits.sort(key=lambda v:v[0])
 if len(hits)>1 and hits[1][0]-hits[0][0]<5:return
 _,p,xx,yy=hits[0]
 return p,xx,yy

def get_effect(assocs,arm,a,b,items):
 matches=[]
 for assoc in assocs:
  l,h=assoc['candidate'];ef=assoc['effect_id'];q=assoc['arms'].get(arm,{})
  if not l<=a<b<=h or not q.get('source_hint'):continue
  if any(s['reference'] not in ('',ef) for s in items):continue
  matches.append(assoc)
 if len(matches)==1:return matches[0]

def attempt(ep,items,assoc,raw,z,tr,f,j,frames,log):
 uid=ep['episode_uid'];task=ep['task_name'];arm=items[0]['arm']
 a,b=items[0]['lo'],items[-1]['hi'];ef=assoc['effect_id'];lo,hi=assoc['candidate']
 sl=slice(a,b+1);xy,xyz,g,pv=raw[arm];tcp=z[arm+'_tcp_2d'][sl]
 G=g[sl];N=len(G)
 if N<5:return 'short'
 if not pv[sl].all() or not np.isfinite(tcp).all() or (norm(np.diff(xyz[sl],axis=0))>cfg['jump_m']).any():return 'projection'
 if np.max(G)>=cfg['grip_band'] or np.ptp(G)>.10:return 'not_stable_grip'
 # Require a prior closing event and no release through this movement.
 if not np.any(g[max(0,a-120):a]>=cfg['grip_band']):return 'no_closure'
 if norm(tcp-tcp[0]).max()<8:return 'no_transport'
 if task=='deposit_coin':
  other='left' if arm=='right' else 'right'
  if np.any(raw[other][2][sl]<cfg['grip_band']):return 'shared_grip'
 k=slice(a-lo,b-lo+1)
 T=tr[ef+'_representative_track'];gen=tr[ef+'_point_generation']
 legal=legal_frames(j,assoc,lo,len(T),gen)[k]
 if not legal.all():return 'backfilled_prompt'
 observed=tr[ef+'_mask_validity'][k].astype(bool)&np.isfinite(T[k]).all(1)
 if not observed[0]:return 'missing_issue'
 seed=issue_mask(uid,ef,a,lo)
 if seed is None:return 'missing_issue'
 sy,sx=np.where(seed>0);area=len(sx)
 if area<15 or np.min((sx-tcp[0,0])**2+(sy-tcp[0,1])**2)>18**2:return 'off_grip'
 origin=np.array([sx.mean(),sy.mean()])
 if norm(origin-tcp[0])>24 or max(np.ptp(sx),np.ptp(sy))>64:return 'large_or_offset'
 def rgb(t):
  if t not in frames:frames[t]=cv2.imdecode(np.frombuffer(f['vision/cam_head/colors'][t],np.uint8),1)
  return frames[t]
 sig=signature(rgb(a),seed,task)
 if not sig:return 'indistinct_reference'
 log['mode']=sig[0]
 H=projectors(z,f,arm,sl)
 # Back-project the observed foreground at the measured TCP depth. The local
 # point is an attachment proxy, not an observed centre of mass or a 6D pose.
 anchor=np.linalg.solve(H[0,:,:3],np.r_[origin,1]*H[0,2,3]-H[0,:,3])
 # For a compact instance at the measured grasp centre, use the contact
 # point directly. The proxy is explicitly tagged and is not object pose GT.
 centred=np.min(norm(np.stack([sx,sy],1)-tcp[0]))<=3 and norm(origin-tcp[0])<=9
 log['proxy']='tcp_contact' if centred else 'local_anchor'
 if centred:anchor=np.zeros(3)
 hints=predict(H,anchor)
 prompts=next((o for o in j.get('objects',[]) if o['object_id']==assoc['object_id']),None)
 boxes=prompts['resolved_bbox'] if prompts else j['active_object_bbox']
 boxok=prompts['resolved_bbox_valid'] if prompts else j['bbox_valid']
 nut_radius=np.percentile(norm(np.stack([sx,sy],1)-origin),98) if task=='fasten_screws' and (j['subtasks'][int(ef[1:])].get('place_target') or {}).get('kind')=='screw' else None
 def detect(i,p):
  t=a+i
  return component(rgb(t),p,np.array(boxes[t],int) if boxok[t] else None,sig,area,tcp[i],nut_radius)
 # Start with an observation available at issue, never with an offset learned from the future.
 first=detect(0,origin)
 if first is None or np.mean(seed[first[2],first[1]]>0)<.5:return 'ambiguous_reference'
 # Verify the physical hypothesis using sparse withheld views. No per-frame
 # object positions are needed to generate the proxy path.
 probe=np.unique(np.linspace(0,N-1,max(5,1+int(np.ceil((N-1)/8)))).round().astype(int))
 hits=[None]*N;hits[0]=first
 for i in probe[1:]:hits[i]=detect(i,hints[i])
 idx=np.array([i for i in probe if hits[i] is not None],int)
 log.update(probes=len(probe),observed=len(idx),original_seen=int(observed.sum()))
 if len(idx)<max(4,.7*len(probe)) or idx[-1]<N-1-3 or max(np.diff(idx))>16:return 'unverified_interval'
 points=np.array([hits[i][0] for i in idx])
 # Do not accept smooth but wrong tracks on table textures or a neighbouring part.
 agreement=norm(T[k][idx]-points)<10
 support=observed[idx]&agreement
 if not support[0] or not support[1:].any():return 'unconfirmed_identity'
 residual=norm(hints[idx]-points)
 log.update(error90=round(float(np.percentile(residual[1:],90)),2),support=int(support.sum()),
            offset_mm=np.round(anchor*1000,2).tolist(),offset_px=round(float(norm(origin-tcp[0])),2))
 # If sparse evidence is ambiguous, inspect all available RGB frames using
 # the same spatial error bounds. No fabricated masks and no looser tolerance.
 if log['error90']>9:
  for i in range(1,N):
   if i not in probe:hits[i]=detect(i,hints[i])
  iii=np.array([i for i in range(N) if hits[i] is not None])
  residual=norm(hints[iii]-np.array([hits[i][0] for i in iii]))
  log['dense90']=round(float(np.percentile(residual[1:],90)),2)
  if len(iii)<.85*N:return 'slip_or_bad_anchor'
  if log['dense90']>9:
   # A centred contact can still be a poor proxy for a rotating asymmetric part.
   # Estimate a local offset and reject it unless held-out time blocks agree.
   full=np.array([hits[i][0] for i in iii]);errs=[]
   for block in np.array_split(np.arange(len(iii)),3):
    train=np.setdiff1d(np.arange(len(iii)),block)
    off=fit(H[iii[train]],full[train])
    errs.extend(norm(predict(H[iii[block]],off)-full[block]))
   log['heldout90']=round(float(np.percentile(errs,90)),2)
   if log['heldout90']>9:return 'slip_or_bad_anchor'
   anchor=fit(H[iii],full);hints=predict(H,anchor)
   residual=norm(hints[iii]-full)
   if norm(hints[0]-origin)>9 or np.percentile(residual,90)>9:return 'inconsistent_anchor'
   log.update(proxy='fitted_anchor',offset_mm=np.round(anchor*1000,2).tolist())
 if norm(anchor)>.06 or np.max(residual)>12:return 'slip_or_bad_anchor'
 if norm(points-points[0]).max()<8 or norm(points[-1]-points[0])<5:return 'insufficient_object_motion'
 v=np.diff(points,axis=0);w=np.diff(tcp[idx],axis=0)
 moving=(norm(v)>1)&(norm(w)>1)
 if moving.sum()<2 or np.mean(((v*w).sum(1)/np.maximum(norm(v)*norm(w),1e-6))[moving]>.45)<.65:return 'weak_co_motion'
 if norm(np.diff(hints,axis=0)).max()>40:return 'jump'
 dense=((hints+.5)*[.5,256/480]-.5).astype('f')
 if not np.isfinite(dense).all() or (dense<0).any() or (dense>=[320,256]).any() or norm(np.ptp(dense,axis=0))<cfg['min_path_px']:return 'canvas'
 # Separate path validity from measured instance mask availability. Cache only
 # compact foreground pixels. Never rasterize a projected point as an object mask.
 ok=np.ones(N,bool)
 for i in np.flatnonzero(observed):
  if hits[i] is not None or i in probe or norm(T[k][i]-hints[i])>10:continue
  hits[i]=detect(i,hints[i])
 for i,hit in enumerate(hits):
  if not i or hit is None:continue
  point,X,Y=hit
  # A plug and a same-colour socket may form a single connected region.
  # Never expose this union to the object mask target.
  merged=len(X)>1.65*max(area,len(first[1])) or max(np.ptp(X),np.ptp(Y))>1.55*max(np.ptp(sx),np.ptp(sy))
  spread=np.percentile(norm(np.stack([X,Y],1)-hints[i]),95)
  if merged or spread>1.5*max(9,np.percentile(norm(np.stack([sx,sy],1)-origin),98)) or norm(point-hints[i])>10:hits[i]=None
 log['mask_frames']=sum(v is not None for v in hits)
 return dense,ok,hits
def recover(ep,verbose=False):
 uid=ep['episode_uid'];task=ep['task_name'];seq=sequence(uid);d=A/uid
 assocs=load(d/'arm_object_associations.json')
 raw=record(uid);j=load(ep['annotation_path']);changes={};logs=[];pm={};frames={}
 with h5py.File(ep['episode_path']) as f,np.load(d/'eef_tracks.npz') as z,np.load(d/'object_tracks.npz') as tr:
  for arm in arms:
   for group in groups(seq,arm):
    if not any(s['kind']=='EEF' for s in group):continue
    a,b=group[0]['lo'],group[-1]['hi'];assoc=get_effect(assocs,arm,a,b,group)
    log=dict(uid=uid,task=task,arm=arm,a=a,b=b,parts=len(group),status='no_unique_instance')
    logs.append(log)
    if not assoc:continue
    if any(s['reference']==assoc['effect_id'] and s['arm']!=arm and s['lo']<b and s['hi']>a and s['kind']=='OBJECT' for s in seq):
     log['status']='shared_effect';continue
    ef=assoc['effect_id'];log['ef']=ef
    result=attempt(ep,group,assoc,raw,z,tr,f,j,frames,log)
    if isinstance(result,str):log['status']=result;continue
    dense,ok,hits=result
    log['status']='accepted';changes[group[0]['id']]=(group,dense,ok,hits,assoc,log)
 if verbose:
  for log in logs:print(log)
 return changes,logs
def episodes(tasks):
 return pq.read_table(M/'episodes.parquet',filters=[('task_name','in',tasks)]).to_pylist()
if __name__=='__main__':
 for ep in episodes(['deposit_coin','fasten_screws']):
  if ep['episode_uid'].endswith('0000000'):recover(ep,True)
