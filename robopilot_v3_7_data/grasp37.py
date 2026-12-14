"""Evidence for a carried object. No visual centroid is used to draw its path."""
from pathlib import Path
import cv2, numpy as np, yaml
from dynamic import cfg, motion, runs, norm, arms, A, load
from grasp import TASKS
from clean_objects import legal_frames
from tracking import candidates
cv2.setNumThreads(1)
ROOT37=Path(__file__).resolve().parent
C=yaml.safe_load((ROOT37/'configs/grasp.yaml').read_text())
RIGID=set(TASKS)|{'pour_balls_into_vase','pour_liquid_into_cup','match_and_pick_from_conveyor'}
ROLES={'carry','gripped_motion','lift_hold','turn_with_translation','ambiguous_shared_tcp'}
def eligible(s):
 return s['kind']=='EEF' and s['role'] in ROLES and not s['next_id']

def cycles(task,seq,raw):
 for arm in arms:
  xy,xyz,g,pv=raw[arm]; segs=[s for s in seq if s['arm']==arm and eligible(s)]
  if not segs:continue
  for close,last in runs(g<cfg['grip_band']):
   group=[s for s in segs if s['lo']<last and close<s['hi']]
   if not group:continue
   # Keep the sustained grasp between finger ramps. Allow movement during
   # closure and relaxation; those edges remain EEF if outside the grasp.
   width=g[close:last+1];mid=float(np.median(width))
   ix=np.flatnonzero(width<=mid+.05)
   a=close+int(ix[0]);h=close+int(ix[-1])
   for l,b in runs(g[a:h+1]<=mid+.10):
    lo,hi=a+l,a+b
    if hi-lo<4:continue
    mv=np.flatnonzero(motion(xyz[lo:hi+1]))+lo
    if len(mv)<C['min_steps']:continue
    l,h1=int(mv[0]),int(mv[-1])+1
    group1=[s for s in group if s['lo']<h1 and l<s['hi']]
    if not group1:continue
    yield arm,close,last,l,h1,group1

def direction(v,w):
 ok=(norm(v)>.45)&(norm(w)>.4)
 score=np.sum(v*w,axis=-1)/np.maximum(1e-6,norm(v)*norm(w))
 return ok,ok&(score>C['min_cosine'])

def evidence(ep,seq,raw,tr,j,assoc,boxes,arm,close,last,l,h,group,log):
 xy,xyz,g,pv=raw[arm];tcp=(xy+.5)*[2,1.875]-.5
 if not close or g[close-1]<cfg['grip_band']:return 'no_closure'
 if not pv[l:h+1].all() or not np.isfinite(tcp[l:h+1]).all() or norm(np.diff(xyz[l:h+1],axis=0)).max()>cfg['jump_m']:return 'invalid_geometry'
 if norm(tcp[l:h+1]-tcp[l]).max()<C['min_motion_px']:return 'tiny'
 other=arms[1-arms.index(arm)]
 if ep['task_name']=='deposit_coin' and (raw[other][2][l:h+1]<cfg['grip_band']).any():return 'handoff_overlap'
 matches=[]
 for q in assoc:
  i,b=q['candidate']
  if not i<=l<h<=b or not q['arms'].get(arm,{}).get('source_hint'):continue
  if any(s['reference'] and s['reference']!=q['effect_id'] for s in group):continue
  matches.append(q)
 if len(matches)!=1:return 'ambiguous_instance' if matches else 'no_instance'
 q=matches[0];ef=q['effect_id'];i,b=q['candidate'];log['effect']=ef
 if any(s['arm']==other and s['kind']=='OBJECT' and s['reference']==ef and s['lo']<h and s['hi']>l for s in seq):return 'shared_object'
 if q['arms'].get(other,{}).get('source_hint') and np.any(raw[other][2][l:h+1]<cfg['grip_band']):return 'possible_shared_grip'
 box=boxes[ef];assert (box['l'],box['r'],box['oid'])==(i,b,q['object_id'])
 gen=tr[ef+'_point_generation'];points=tr[ef+'_point_tracks'];vis=tr[ef+'_point_visibility'].astype(bool)
 score=tr[ef+'_tracking_confidence']
 known=tr[ef+'_mask_validity'].astype(bool)&legal_frames(j,q,i,len(gen),gen)&box['ok'][i:b+1]
 sl=slice(l-i,h-i+1);p=points[sl];v=vis[sl]&known[sl,None];t=tcp[l:h+1]
 # Distances to actual foreground samples, independent of object size.
 d=np.where(v,norm(p-t[:,None]),np.inf).min(1)
 near=d<=C['contact_px'];seen=v.sum(1)>=C['min_points']
 u=max(1,len(t)//3)
 log.update(near=int(near.sum()),early=int(near[:u+1].sum()),late=int(near[-u:].sum()),seen=int(seen.sum()))
 if near.sum()<3:return 'missing_contact'
 if not near[:u+1].any():
  # Delayed visibility can verify an already closed grasp, never furnish an earlier mask.
  if seen[:u+1].any() or np.ptp(g[l:h+1])>.10 or near.sum()<5:return 'missing_contact'
  log['occluded_start']=True
 if not near[-u:].any():
  # Only extend through missing observations. Evidence of separation vetoes carry.
  if seen[-u:].any() or np.ptp(g[l:h+1])>.10 or near.sum()<5:return 'separation_or_ambiguous'
  log['occluded_tail']=True
 # Frame-to-frame material motion: no matching points across SAM resets.
 pair=v[:-1]&v[1:]&(np.diff(gen[sl])==0)[:,None]
 valid=(pair.sum(1)>=C['min_points'])&near[:-1]&near[1:]
 if valid.sum()<3:return 'short_support'
 disp=np.where(pair[valid,:,None],np.diff(p,axis=0)[valid],np.nan)
 delta=np.nanmedian(disp,axis=1);w=np.diff(t,axis=0)[valid]
 moving,agree=direction(delta,w)
 log.update(co_steps=int(agree.sum()),co_ratio=round(float(agree.sum()/max(1,moving.sum())),3))
 if agree.sum()<C['min_steps'] or agree.sum()<C['min_agreement']*moving.sum():return 'weak_comotion'
 if norm(delta[agree].sum(0))<C['min_motion_px'] and norm(np.ptp(np.cumsum(delta[agree],axis=0),axis=0))<C['min_motion_px']:return 'weak_displacement'
 # Guard against a drifting/dropped object followed by reacquisition.
 apart=seen&~near
 # The visible part may be the distal end. Detect actual divergence
 # within a single track generation rather than how far the centre is.
 rep=tr[ef+'_representative_track'][sl]
 divergence=apart[1:]&seen[:-1]&(np.diff(gen[sl])==0)&(norm(np.diff(t,axis=0))>1.)
 dv=np.diff(rep,axis=0);dt=np.diff(t,axis=0)
 divergence &= ((dv*dt).sum(1)<.2*norm(dt)**2)
 suspect=[l+(x+y)//2 for x,y in runs(divergence) if y-x+1>=cfg['rest']]
 log['distant_observations']=int(apart.sum())
 if np.max(np.abs(np.diff(g[l:h+1])))>.10:return 'grip_transition'
 stream=MaskStream(ep['episode_uid'],ef,i,known,score,gen,vis,points,box,tcp,close,l,h)
 stream.suspect=suspect
 return stream

class MaskStream:
 def __init__(self,uid,ef,base,known,score,gen,vis,pts,box,tcp,close,l,h):
  self.ef=ef;self.base=base;self.tcp=tcp;self.close=close;self.l=l;self.h=h
  self.known=known&(score>=C['min_mask_score'])&(vis.sum(1)>=C['min_points'])
  self.vis=vis;self.pts=pts;self.box=box;self.gen=gen
  self.cache={}
  with np.load(A/uid/'object_masks'/(ef+'.npz')) as f:self.png=f['png'];self.off=f['offsets']
 def mask(self,t):
  if t not in self.cache:self.cache[t]=self.read(t)
  return self.cache[t]
 def read(self,t,contact=True):
  i=t-self.base
  if i<0 or i>=len(self.known) or not self.known[i]:return
  a,b=self.off[i:i+2]
  if a==b:return
  # Work on the original instance region. Remove detached background fragments.
  x,y,X,Y=np.rint(self.box['box'][t]).astype(int)
  im=cv2.imdecode(self.png[a:b],0)[y:Y,x:X]
  if not im.size:return
  n,lab,stats,_=cv2.connectedComponentsWithStats(im,8)
  if n<2:return
  k=1+stats[1:,4].argmax();area=stats[k,4]
  if area<C['min_area'] or area<C['component_fraction']*stats[1:,4].sum():return
  py,px=np.where(lab==k);px+=x;py+=y
  if contact and t>=self.close and np.min((px-self.tcp[t,0])**2+(py-self.tcp[t,1])**2)>C['contact_px']**2:return
  pts=self.pts[i,self.vis[i]]
  u,v=np.rint(pts).astype(int).T;u-=x;v-=y
  inside=(u>=0)&(v>=0)&(u<im.shape[1])&(v<im.shape[0])
  if (lab[v[inside],u[inside]]==k).sum()<max(C['min_points'],.5*len(pts)):return
  return np.stack([px,py]).astype('uint16')
 def reference(self,issue):
  # Prefer an observed mask from just before closure over a hand-occluded one.
  lo=max(self.base,self.close-C['lookback'])
  # Prefer a pre-contact keyframe, before fingers can hide the instance.
  before=list(range(min(issue,self.close-1),lo-1,-1))
  before.sort(key=lambda t:(not self.is_key(t),abs(self.close-8-t)))
  for t in before+list(range(issue,max(lo,self.close)-1,-1)):
   m=self.mask(t)
   if m is None:continue
   if t<self.close and self.close<=issue:
    # Pre-grasp mask must be reachable at this grasp, not a different nearby item.
    if np.min(norm(m.T-self.tcp[self.close]))>C['contact_px']:continue
   return t
  return -1

 def is_key(self,t):
  i=t-self.base
  return 0<=i<len(self.gen) and self.gen[i]>=0 and (not i or self.gen[i]!=self.gen[i-1])
