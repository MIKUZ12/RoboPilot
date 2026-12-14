from dynamic import *
from build import curve

def turns(x,valid):
 # Find sustained direction reversals on an ordered polyline, ignoring micro-jitter.
 ix=vertices(x)
 if len(ix)<3:return []
 p=x[ix];out=[]
 for k in range(1,len(ix)-1):
  if not valid[ix[k]]:continue
  ds=norm(p-p[k]);before=np.where(ds[:k]>=cfg['turn_px'])[0];after=np.where(ds[k+1:]>=cfg['turn_px'])[0]
  if len(before) and len(after):
   a=before[-1];b=k+1+after[0]
   if (p[k]-p[a])@(p[b]-p[k])<cfg['turn_cos']*ds[a]*ds[b]:
    if not out or norm(x[out[-1]]-p[k])>=cfg['turn_px']:out.append(int(ix[k]))
 return out

def parts(x,valid,l,h,breaks,rests,split_turns):
 edges=sorted({l,h,*breaks,*[i for r in rests for i in r]})
 for a,b in zip(edges,edges[1:]):
  if (a,b) in rests:continue
  lo,hi=a-l,b-l+1
  cuts=[a]+([a+i for i in turns(x[lo:hi],valid[lo:hi])] if split_turns else [])+[b]
  yield from zip(cuts,cuts[1:])

def segments(uid,data):
 d=V/'annotations'/uid;static=load(d/'conditions.json');plans=load(d/'schedule.json')
 refs=load(A/uid/'object_references.json');seq=[]
 by_effect={}
 for p in plans.values():
  for b in p['times']:
   if b['sid'].startswith('obj_'):by_effect.setdefault(b['sid'],[]).append(b)
 with np.load(d/'progress.npz') as pm:
  for pid,p in plans.items():
   arm=p['arm'];xy,xyz,g,pv=data[arm];times=p['times']
   edges=[i for a,b in runs(g<cfg['grip_band']) if b-a+1>=cfg['min_hold'] for i in (a,b+1)]
   for j,(s,b) in enumerate(zip(static[pid]['segments'],times)):
    l,h=b['lo'],b['hi'];kind=s['entity'];ef=s['reference'] or '';src=b['source']
    if h<=l:continue
    obj=kind=='OBJECT'
    shared=by_effect.get(b['sid'],[])
    if len(shared)>1:
     spread=max(np.ptp([i[k] for i in shared]) for k in ('lo','hi'))
     if spread>cfg['rest']:
      # Shared identity with inconsistent participation: use only measured TCP motion.
      obj=False;kind='EEF';ef='';src='ambiguous_shared_tcp'
     else:
      l=max(i['lo'] for i in shared);h=min(i['hi'] for i in shared)
      if h<=l:continue
    start=p['issue'] if ef in p.get('early',{}) else refs[ef]['reference_frame'] if ef else -1
    if ef:assert start<=l
    base=dict(arm=arm,pid=pid,sid=b['sid'],source=src,kind=kind,confidence=float(p['confidence']),uncertain=bool(p['uncertain']),next_id=0)
    if obj:
     x,valid=curve(pm,dict(b,lo=l,hi=h))
     # Only use valid knots; missing per-frame targets remain unknown.
     if not valid[0] or not valid[-1] or not np.isfinite(x).all():continue
     breaks=[];rests=[]
     # A brief, stationary grasp belongs to the impending transport. Split prolonged
     # support when the acting TCP stays still, even if masks on a support drift.
     still=~motion(xyz[l:h+1])
     if len(shared)>1:still=np.logical_and.reduce([~motion(data[a][1][l:h+1]) for a in arms])
     for u,w in runs(still):
      if w-u+1>=cfg['support_rest']:rests.append((l+u,l+w+1))
     if rests:base['uncertain']=True
    else:
     x=xy[l:h+1];valid=pv[l:h+1]
     if not np.isfinite(x).all():continue
     breaks=[q for q in edges if l<q<h]
     if src in ('press','strike'):
      k=l+int(np.argmin(xyz[l:h+1,2]))
      if l<k<h:breaks.append(k)
     rests=[]
     for u,w in runs(~motion(xyz[l:h+1])):
      if w-u+1>=cfg['rest']:
       # Keep the grip event within a stop for phase attribution; no path spans a wait.
       v=[l+u]+[q for q in breaks if l+u<q<l+w+1]+[l+w+1]
       rests+=list(zip(v,v[1:]))
    unit=b['sid'] if not obj else arm+'_'+b['sid']
    if src=='ambiguous_shared_tcp':base['uncertain']=True
    for a,z in parts(x,valid,l,h,breaks,rests,not obj or src=="push" or uid.startswith("push_T__")):
     if obj:role='object'
     elif src in ('press','strike'):role=src+('_down' if a<k else '_up')
     elif src in ('grasp','handoff','screw_transfer','tilt_hold','lift_hold','container_tilt_or_support'):
      role='carry' if g[a]<cfg['grip_band'] else 'approach' if any(q>a for q in breaks) else 'withdraw'
     else:role=src
     ref=ef if role!='withdraw' else ''
     if src=='withdrawal' and j>0 and times[j-1]['sid'].startswith('obj_'):unit=arm+'_'+times[j-1]['sid']
     if obj and (not valid[a-l] or not valid[z-l]):continue
     seg=dict(**base,unit=unit,role=role,lo=a,hi=z,reference=ref,ref_start=start if ref else -1)
     # Adjacent TCP approach to the same physical grasp only; no connector between targets.
     if obj and a==l and seq and j>0:
      prev=seq[-1]
      if (prev['pid']==pid and prev['sid']==times[j-1]['sid'] and prev['role']=='approach'
          and prev['hi']==l-1 and valid[0] and valid[z-l] and norm(np.ptp(x[:z-l+1],axis=0))>=cfg['min_path_px']
          and pv[l] and g[max(l-1,0)]>=cfg['grip_band'] and g[l]<cfg['grip_band']
          and (x[:z-l+1]>=0).all() and (x[:z-l+1]<[320,256]).all()):
       prev.update(hi=l,next_id=len(seq)+1,unit=unit,ref_start=start)
     seq.append(seg)
 return seq

def conveyor(uid,data):
 # Only use the last confirmed close at the belt. A lift cut off by episode end
 # has no demonstrated destination. Keep it for intent accounting and native actions.
 out=[]
 for a,(xy,x,g,pv) in data.items():
  ev=[(i,j) for i,j in runs(g<cfg['grip_band']) if j-i+1>=cfg['min_hold']]
  if not ev:continue
  close,last=ev[-1]
  if last!=len(g)-1 or x[last,2]-x[close,2]<cfg['belt_lift_m']:continue
  early=ev[-2][1]+1 if len(ev)>1 else 0
  mv=np.flatnonzero(motion(x)[early:close])
  if not len(mv):continue
  start=early+int(mv[0]);hidden=np.flatnonzero(~pv[start:close+1].astype(bool))
  if len(hidden):start+=int(hidden[-1])+1
  if start>=close:continue
  base=dict(arm=a,kind='EEF',unit=a+'_pick',confidence=.72,uncertain=True,source='belt_close')
  for l,h in parts(xy[start:close+1],pv[start:close+1],start,close,[],[],True):
   out.append(dict(**base,lo=l,hi=h,role='intercept'))
  # A true stationary end of lift permits a lift instruction.
  stop=runs(~motion(x[close:]))
  finish=stop[-1][0]+close if stop and stop[-1][1]==last-close-1 and stop[-1][1]-stop[-1][0]+1>=cfg['rest'] else None
  if finish is not None and finish>close and x[finish,2]>x[close,2]+.01:
   out.append(dict(**base,lo=close,hi=finish,role='lift_hold'))
 return out
