"""Per-arm intent lifetimes and physical state labels. Only the loader emits model inputs."""
from dynamic import *
GRASP_SOURCES=('tcp_contact','local_anchor','fitted_anchor')
ATTACHED_SOURCES=GRASP_SOURCES+('grasp_center',)
def extend(s,nxt,track,n,pm):
 # A real closed hold or finger transition can outlast translation. Do not extend home/idle.
 xy,xyz,g,pv=track;h=s['hi'];stop=nxt['lo'] if nxt else n
 if h>=stop or s['role'] in ('withdraw','withdrawal','free_motion','connector','intercept','strike_up','press_up'):return h
 same=nxt and s['unit']==nxt['unit']
 if not same and not g[h]<cfg['grip_band']:return h
 j=np.arange(h,stop)
 near=pv[j].astype(bool)&(norm(xy[j]-xy[h])<=cfg['hold_px'])&np.r_[True,~motion(xyz[h:stop])]
 if s['kind']=='OBJECT':
  key=s['sid']+'_curve_';i=h-int(pm[key+'start'])
  x=pm[key+'dense'][i:i+len(j)];ok=pm[key+'valid'][i:i+len(j)]
  near[len(x):]=False
  near[:len(x)]&=ok.astype(bool)&(norm(x-x[0])<=cfg['hold_px'])
 # Only a sustained grasp or the stationary interval containing a finger change.
 grip=g[j]<cfg['grip_band']
 dur=int(np.logical_and.accumulate(near).sum())
 if dur<cfg['min_hold']:return h
 if not grip[:dur].any() and np.ptp(g[j[:dur]])<.1:return h
 if grip[0] and not same:dur=min(dur,int(np.logical_and.accumulate(grip).sum()))
 return h+dur

def schedule(arm,seq,track,n,pm,masks,belt,curve):
 xy,xyz,g,pv=track
 segments=sorted([s for s in seq if s['arm']==arm],key=lambda s:s['lo'])
 idx=np.zeros(n,'i');unit=idx.copy();count=idx.copy();issue=idx.copy();end=idx.copy();until=idx.copy()
 ref=np.zeros(n,bool);unc=ref.copy();contact=ref.copy();conf=np.ones(n,'f')
 entity=np.full(n,'NONE',dtype='U8');why=np.full(n,'no_segment',dtype='U24');role=np.full(n,'idle',dtype='U36')
 u={};ready={}
 for k,s in enumerate(segments):
  l,h=s['lo'],s['hi'];assert 0<=l<h<n and not unit[l:h].any()
  nxt=segments[k+1] if k+1<len(segments) else None
  obj=s['kind']=='OBJECT'
  if obj:
   x,ok=curve(pm,s)
   # A newly observed object on an existing grasp is not a new contact.
   contact[l]|=s['source'] not in ('mallet_tip','verified_track')+ATTACHED_SOURCES
  else:x,ok=xy[l:h+1],pv[l:h+1].astype(bool)
  valid=ok&np.isfinite(x).all(1)
  if not s.get('extended_projection',False):valid&=(x>=0).all(1)&(x<[320,256]).all(1)
  # A repair must not erase a previously recorded boundary in the sampling metadata.
  if 'original_contact' in s:contact[s['original_contact']]=True
  if not obj:valid[:-1]&=norm(np.diff(xyz[l:h+1],axis=0))<=cfg['jump_m']
  # One issue, one spatial path. A reentry can only start after the last invalid TCP.
  start=l
  if not obj and not valid.all():start+=int(np.flatnonzero(~valid)[-1])+1
  if belt and s['role']=='intercept':
   box=np.asarray(belt['active_object_bbox'])[l:h];vis=np.asarray(belt['bbox_valid'],bool)[l:h]
   goal=(x[-1,0]+.5)*belt['image_shape'][1]/320-.5
   aligned=vis&(box[:,0]<=goal)&(goal<=box[:,2])
   # The belt is moving. Issue only for a visually grounded, uninterrupted intercept.
   z=np.flatnonzero(~aligned)
   if len(z):start=max(start,l+int(z[-1])+1)
   why[l:min(start,h)]='belt_ambiguous'
  elif start>l:why[l:h]='invalid_geometry'
  stop=extend(s,nxt,track,n,pm)
  physical_stop=stop
  if s['source'] in ATTACHED_SOURCES:
   # Release while stationary belongs to this grasp. Do not make it a new
   # intent or extrapolate an attachment past the last stable grip frame.
   physical_stop=extend(dict(s,kind='EEF'),nxt,track,n,pm)
   physical_stop=max(physical_stop,min(h+1,nxt['lo'] if nxt else n))
   # Keep a reached goal (not a moving proxy) during the original stationary
   # hold. The trajectory ends at h, and future object masks still need evidence.
   if s['source']=='grasp_center':
    physical_stop=min(physical_stop,s['last']+1)
   stop=physical_stop
  unit[l:physical_stop]=u.setdefault(s['unit'],len(u)+1);role[l:h]=s['role'];role[h:physical_stop]='hold'
  if start>=h:continue
  if not valid[start-l] or not valid[-1] or (obj and not np.isfinite(x).all()):
   why[start:h]='invalid_geometry';continue
  if norm(np.ptp(x[start-l:],axis=0))<cfg['min_path_px']:
   why[start:h]='tiny_segment';continue
  ready[s['id']]=(start,stop)
 # One intent may include a verified approach and the corresponding object move.
 for s in segments:
  k=s['id']
  if k not in ready:continue
  l,b=ready[k]
  if idx[l]:continue
  z=s;pair=s['next_id']
  if pair in ready:
   other=seq[pair-1];ef=other['reference']
   if (0<=other['reference_frame']<=l if other['source']=='grasp_center' else l>=other['ref_start'] and masks[ef][l]):
    z=other;b=ready[pair][1]
  ef=z['reference'];r=bool(z['source']!='grasp_center' and ef and l>=z['ref_start'] and masks[ef][l])
  # A verified grasp can carry a path without an observable reference (V3.7).
  if z['source']=='grasp_center':
   r=0<=z['reference_frame']<=l
  elif z['kind']=='OBJECT' and not r:
   why[l:b]='missing_reference';continue
  sl=slice(l,b);assert not idx[sl].any()
  idx[sl]=k;issue[sl]=l;count[sl]=1+int(z is not s);ref[sl]=r
  entity[sl]=s['kind'];end[sl]=z['hi'];until[sl]=b
  why[sl]='issued';why[z['hi']:b]='held'
  unc[sl]=s['uncertain'] or z['uncertain'];conf[sl]=min(s['confidence'],z['confidence'])
 # An open return to measured home after release is a compatible tail.
 # Keep the issued paths separate, sharing only the intent-risk assignment.
 home_return=np.zeros(n,bool)
 for prev,seg in zip(segments,segments[1:]):
  l,h=seg['lo'],seg['hi']
  if (seg['role'] in ('free_motion','connector') and prev['role'] in ('object','withdrawal','withdraw')
      and 0<=l-prev['hi']<=cfg['return_gap'] and (g[l:h+1]>=cfg['grip_band']).all()
      and norm(xyz[l]-xyz[0])>cfg['home_m'] and norm(xyz[h]-xyz[0])<=cfg['home_m']):
   unit[l:h]=unit[prev['lo']]
   home_return[l:h]=True
 if belt and unit.any():
  k=np.flatnonzero(unit)[-1]
  if (g[k+1:]<cfg['grip_band']).all():unit[k+1:]=unit[k]
 pos=np.flatnonzero(unit)
 for k in np.flatnonzero(np.diff(pos)>1):
  i,j=pos[k:k+2]
  if unit[i]==unit[j]:unit[i:j]=unit[i]
 # Map each clip to its own physical unit, with no look-ahead into the next operation.
 return dict(plan_id=idx,segments=count,issue=issue,until=until,goal=end,reference_present=ref,entity=entity),dict(
  role=role,reason=why,unit=unit,uncertain=unc,confidence=conf,contact=contact,home_return=home_return)

def classify(uid,task,n,data,seq,pm,masks,belt,curve,lifetime=None):
 import pyarrow as pa
 t=np.arange(n-1,dtype='i');f=t[:,None]+np.arange(1,33);real=f<n;f=f.clip(max=n-1);den=real.sum(1)
 win=dict(episode_uid=[uid]*len(t),task_name=[task]*len(t),t=t)
 meta=dict(episode_uid=win['episode_uid'],t=t,real_actions=den)
 new=np.zeros_like(real);unknown=new.copy()
 anyplan=np.zeros(len(t),bool);usable=anyplan.copy();unc=anyplan.copy();switch=anyplan.copy();critical=anyplan.copy()
 conf=np.ones(len(t),'f')
 for a in arms:
  xy,xyz,g,pv=data[a]
  fields,info=schedule(a,seq,data[a],n,pm,masks,belt,curve)
  if lifetime is not None:lifetime(a,fields,info)
  active=fields['plan_id'][t]>0;anyplan|=active
  units=info['unit'];high=np.r_[False,motion(xyz)]|(np.abs(np.diff(g,prepend=g[0]))>.1)
  event=np.r_[False,np.diff(g<.5)]|info['contact']
  outside=real&(units[f]!=units[t,None])
  unseen=outside&(units[f]!=0)&high[f];unk=real&(units[f]==0)&high[f]
  new|=unseen;unknown|=unk;urgent=(outside&event[f]).any(1);critical|=urgent
  after=real&active[:,None]&(f>fields['goal'][t,None])
  change=(after&high[f]).any(1)
  ratio=unseen.sum(1)/den;un=unk.sum(1)/den
  risk=urgent|(ratio>cfg['new_ratio'])|(un>.5)|(info['confidence'][t]<cfg['min_conf'])
  keep=active&~risk;usable|=keep
  switch|=change|(~keep&((real&high[f]).any(1)))|(active&risk)
  conf[keep]=np.minimum(conf[keep],info['confidence'][t[keep]])
  unc|=info['uncertain'][t]&keep
  k=a+'_'
  for name,v in fields.items():win[k+name]=np.where(keep,v[t],'NONE' if name=='entity' else np.zeros_like(v[t]))
  meta.update({k+'role':info['role'][t],k+'entity':win[k+'entity'],k+'reason':info['reason'][t],
               k+'home_return':info['home_return'][t],k+'candidate_id':fields['plan_id'][t],k+'conflict':active&risk,k+'new_intent_ratio':ratio,
               k+'tail_ratio':(after&~unseen&~unk).sum(1)/den,k+'unprovided_motion':change})
  for h in cfg['anchors']:
   meta[k+'completed_'+str(h)]=keep&(t+h<n)&(t+h>=fields['goal'][t])
 ratio=new.sum(1)/den;unk=unknown.sum(1)/den
 trans=unc|switch|critical|(ratio>0)|(unk>0)|(conf<cfg['core_conf'])
 quality=np.select([~anyplan,~usable,trans],['NoGuidance','Conflict','Transition'],default='Core')
 win['quality']=quality
 meta.update(quality=quality,confidence=np.where(usable,conf,0),boundary_uncertain=unc,unprovided_event=critical,
             joint_new_intent_ratio=ratio,unknown_ratio=unk)
 return pa.table(win),pa.table(meta)
