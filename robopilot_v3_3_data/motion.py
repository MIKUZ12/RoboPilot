from geometry import *
from scipy.ndimage import gaussian_filter1d,median_filter
def runs(m):
 d=np.diff(np.r_[0,np.asarray(m,int),0])
 return list(zip(np.where(d==1)[0].tolist(),(np.where(d==-1)[0]-1).tolist()))
def smooth(x):
 return gaussian_filter1d(x.astype(float),1,axis=0,mode='nearest') if len(x)>2 else x.astype(float)
def velocity(x):return np.diff(smooth(x),axis=0,prepend=x[:1])
def norm(x):return np.linalg.norm(x,axis=-1)
def movement(x,valid):
 speed=norm(velocity(x));intervals=[]
 for a,b in runs((speed>=rules['motion_low'])&valid):
  if b-a+1<rules['motion_frames'] or speed[a:b+1].max()<rules['motion_high']:continue
  if intervals and a-intervals[-1][1]-1<=rules['merge_gap']:intervals[-1][1]=b
  else:intervals.append([a,b])
 return intervals
def simplify(x):
 # Finite segment distance preserves reversals even on a straight line.
 keep={0,len(x)-1};queue=[(0,len(x)-1)]
 while queue:
  a,b=queue.pop()
  if b-a<2:continue
  u=x[b]-x[a];d=x[a+1:b]-x[a]
  err=norm(d-(d@u/max(1e-9,float(u@u))).clip(0,1)[:,None]*u)
  if err.max()>rules['rdp_px']:
   k=a+1+int(err.argmax());keep.add(k);queue.extend([(a,k),(k,b)])
 return np.array(sorted(keep),int)
def path(x,start,valid):
 if not len(x):return [],None
 # A stationary run must not inherit displacement from neighbouring frames.
 # Clamp the smoothing error and preserve stops, reversals and endpoints.
 p=smooth(x);jump=norm(p-x);large=jump>rules['rdp_px']
 p[large]=x[large]
 step=np.diff(x,axis=0)
 for i,j in runs(norm(step)<=1e-5):p[i:j+2]=x[i]
 if len(step)>1:
  turn=np.flatnonzero((step[1:]*step[:-1]).sum(1)<0)+1
  p[turn]=x[turn]
 p[[0,-1]]=x[[0,-1]]
 arc=np.r_[0,np.cumsum(norm(np.diff(p,axis=0)))]
 idx=simplify(p)
 return p[idx].round(4).tolist(),dict(dense=p.astype('f'),indices=idx,arc=arc,progress=arc/max(arc[-1],1.e-6),valid=valid,start=start)
def evidence(c,tr,z):
 l,r=c['l'],c['r'];valid=tr['mask_validity'];frames=np.arange(l,r+1)
 assoc=dict(effect_id=c['effect'],object_id=c['oid'],candidate=[l,r],participants='Unknown',arms={},reasons=[],source_subtasks=[s['index'] for s in c['subs']])
 if valid.sum()<rules['min_points']:
  assoc['reasons'].append('insufficient_masks');return assoc,None
 x=tr['representative_track'];p=np.stack([np.interp(frames,frames[valid],v[valid]) for v in x.T],1)
 intervals=movement(p,valid)
 assoc['motion']=intervals and (np.array(intervals)+l).tolist()
 if not intervals:
  assoc['reasons'].append('no_resolved_motion_or_hold_only');return assoc,None
 v=velocity(p);m=norm(v)
 moving=(m>rules['motion_low'])&valid&np.r_[False,valid[:-1]]
 sustained=np.zeros(len(p),bool)
 for i,j in intervals:sustained[i:j+1]=True
 moving&=sustained
 parts=[]
 for arm in arms:
  tcp=z[arm+'_tcp_2d'][l:r+1];g=z[arm+'_gripper'][l:r+1]
  vel=velocity(tcp);speed=norm(vel)
  sim=(vel*v).sum(1)/np.maximum(.001,m*speed)
  b=c['box'][l:r+1];dist=norm(tcp-np.clip(tcp,b[:,:2],b[:,2:]))
  near=(dist<=rules['near_px'])&valid
  aligned=(sim>rules['min_cosine'])&(speed>.4)&(speed<3*m+1)&near&moving
  hints=[s for s in c['subs'] if arm in (s.get('grippers') or [s.get('gripper')])]
  supported=near&(g<.85)
  score=int(aligned.sum());fraction=score/max(1,int((moving&near).sum()))
  grip=bool((aligned&supported).sum()>=rules['min_joint_frames'])
  approach=bool(near.any() and np.nanmax(dist[valid])-np.nanmin(dist[valid])>10)
  rec=assoc['arms'][arm]=dict(co_motion=score,agreement=fraction,closed=grip,approach_or_departure=approach,source_hint=bool(hints),near_frames=int(near.sum()),support_possible=bool(supported.sum()>8))
  if score<rules['min_joint_frames'] or fraction<.35 or not (grip or (hints and approach)):continue
  if not hints and not (grip and approach and fraction>.62):continue
  a,b=np.flatnonzero(aligned)[[0,-1]].tolist()
  # Restrict extension to the same grasp. A pause within it is a hold.
  closed=(g<.86)
  if grip:
   ranges=[(int(aligned[i:j+1].sum()),i,j) for i,j in runs(closed)]
   count,a,b=max(ranges)
   if count<rules['min_joint_frames']:continue
   if sum(v>=rules['min_joint_frames'] for v,_,_ in ranges)>1:
    assoc['reasons'].append('multiple_grasps_in_one_track')
   if b==len(g)-1 and z[arm+'_gripper'][r:min(len(z[arm+'_gripper']),r+6)].max()<.86:
    assoc['reasons'].append('release_not_observable')
  elif not hints:continue
  if b<=a:continue
  rec.update(start=l+a,end=l+b,uncertain=bool(not hints or not grip or fraction<.6 or not valid[a] or not valid[b] or (grip and b==len(g)-1)),holds=[[i+l,j+l] for i,j in runs((m<rules['motion_low'])&closed&valid&(frames>=a+l)&(frames<=b+l)) if j-i>=3])
  parts.append(arm)
 if not parts:assoc['reasons'].append('insufficient_joint_evidence');return assoc,None
 assoc['participants']='Both' if len(parts)==2 else parts[0].title()
 start=min(assoc['arms'][a]['start'] for a in parts);end=max(assoc['arms'][a]['end'] for a in parts)
 sub=valid[start-l:end-l+1]
 gaps=runs(~sub)
 assoc.update(start=start,end=end,coverage=float(sub.mean()),max_gap=max([b-a+1 for a,b in gaps] or [0]))
 if assoc['max_gap']>rules['max_gap'] or not sub[0] or not sub[-1]:assoc['reasons'].append('occlusion_or_identity_gap')
 if norm(np.diff(p[start-l:end-l+1],axis=0)).max(initial=0)>40:assoc['reasons'].append('identity_jump')
 if any(not z[a+'_projection_valid'][l:end+1].all() for a in parts):assoc['reasons'].append('projection_invalid')
 if len(parts)==2 and max(assoc['arms'][a]['start'] for a in parts)>min(assoc['arms'][a]['end'] for a in parts):assoc['reasons'].append('unresolved_handoff')
 return assoc,(parts,p,valid)
