"""Read-only audit of issued V3.6 guidance, independent of segment proposal boundaries."""
from grasp import *
from v36_dataset import CleanSide, spec, GRASP_SOURCES
import pandas as pd
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
D=P/'reports'/'scan'
F=P/'manifests'
def motion_support(assoc,a,l,h,tcp,tr):
 """Require independent valid mask observations, local motion and same-arm evidence."""
 i,j=assoc['candidate'];ef=assoc['effect_id']
 if i>l or j<h or not assoc['arms'].get(a,{}).get('source_hint'):return False
 x=tr[ef+'_representative_track'][l-i:h-i+1]
 y=tcp[l:h+1];ok=tr[ef+'_mask_validity'][l-i:h-i+1].astype(bool)&np.isfinite(x).all(1)
 near=ok&(norm(x-y)<=24)
 if near.sum()<5 or not near[:(h-l)//3+1].any() or not near[2*(h-l)//3:].any():return False
 if norm(np.ptp(x[near],axis=0))<8:return False
 v=np.diff(x,axis=0);w=np.diff(y,axis=0)
 move=near[1:]&near[:-1]&(norm(v)>.45)&(norm(w)>.4)
 if move.sum()<3:return False
 cos=(v[move]*w[move]).sum(1)/(norm(v[move])*norm(w[move]))
 return np.sum(cos>.45)>=3 and (cos>.45).mean()>=.65

def audit_task(task):
 def part(path):return pq.read_table(F/(path+'.parquet'),filters=[('task_name','=',task)]).to_pandas()
 eps=part('episodes');table=part('windows');segs=part('segments')
 gids=table.groupby('episode_uid',sort=False).indices
 segid=segs.groupby('episode_uid',sort=False).indices
 plans=[];intervals=[];checks=[];bad=[]
 for ep in eps.to_dict('records'):
  uid=ep['episode_uid'];d=A/uid;w=table.iloc[gids[uid]];n=ep['episode_length']
  assert len(w)==n-1 and np.array_equal(w.t,np.arange(n-1)) and w.physical.nunique()==1
  physical=bool(w.physical.iloc[0]);sc=CleanSide(uid,physical);seq=spec(uid,physical)
  actual=segs.iloc[segid.get(uid,[])].to_dict('records')
  assert len(seq)==len(actual) and all(all(s[k]==r[k] for k in ['id','kind','arm','lo','hi','next_id','sid','source','reference']) for s,r in zip(seq,actual))
  raw=record(uid);assocs=load(d/'arm_object_associations.json')
  aa={b['effect_id']:b for b in assocs}
  good=w.quality.isin(['Core','Transition']).values
  assert np.array_equal(good,(w.left_plan_id.values+w.right_plan_id.values)>0)
  flags=Counter();armtypes={};eligible={};armscan={}
  with np.load(d/'object_tracks.npz') as tr,np.load(d/'eef_tracks.npz') as z:
   for a in arms:
    fields={k[len(a)+1:]:w[k].to_numpy() for k in w if k.startswith(a+'_')}
    xy,xyz,g,pv=raw[a];tcp=z[a+'_tcp_2d'];ids=fields['plan_id']
    off=ids==0;assert np.all(fields['entity'][off]=='NONE') and not fields['segments'][off].any()
    now=np.full(n-1,'OFF',dtype='U8');ref=np.full(n-1,'',dtype='U32')
    armtypes[a]=now;eligible[a]=np.zeros(n-1,bool);armscan[a]=np.zeros(n-1,bool)
    for pid in np.unique(ids[~off]):
     ii=np.flatnonzero(ids==pid);s=seq[pid-1]
     assert s['arm']==a and pid==s['id'] and (fields['entity'][ii]==s['kind']).all()
     assert all(np.all(fields[k][ii]==fields[k][ii[0]]) for k in ('issue','until','goal','segments','reference_present'))
     issue=int(fields['issue'][ii[0]]);until=int(fields['until'][ii[0]]);count=int(fields['segments'][ii[0]])
     assert count in (1,2) and s['lo']<=issue<=ii.min()<=ii.max()<until<=n
     last=s
     if count==2:
      assert s['next_id']>0
      last=seq[s['next_id']-1]
      assert s['kind']=='EEF' and last['kind']=='OBJECT' and s['hi']==last['lo'] and s['unit']==last['unit'] and last['arm']==a
     assert last['hi']==fields['goal'][ii[0]]
     now[ii]='EEF'
     flags['issued_arm_plans']+=1
     if last['kind']!='OBJECT':continue
     l,h=last['lo'],last['hi'];ef=last['reference'];src=last['source']
     cur=ii[ii>=l];now[cur]='OBJ';ref[cur]=ef
     flags['obj_plans']+=1
     x,v=curve(sc.pm,last)
     assert len(x)==h-l+1 and np.isfinite(x).all() and v[0] and v[-1]
     assert fields['reference_present'][ii].all() and last['ref_start']<=issue
     mask=sc.mask(ef,issue)
     assert mask is not None and mask.any()
     if count==2 and s['reference']:
      assert s['ref_start']<=issue and sc.mask(s['reference'],issue).any()
     # Do not count an open pre-grasp or stationary post-release goal as a moving object.
     moving=motion(xyz[l:h+1])
     idx=np.flatnonzero(moving)+l
     open_motion=int(np.sum(g[idx]>=cfg['grip_band']))
     overlap=cur[(cur<h)&(g[cur]>=cfg['grip_band'])&motion(xyz)[cur]]
     origin=(x[0]+.5)*[2.,1.875]-.5
     sep=norm(origin-tcp[l]);q=aa[ef]['arms'].get(a,{})
     if src in GRASP_SOURCES:
      assert np.all(g[l:h+1]<cfg['grip_band']) and np.ptp(g[l:h+1])<=.10
      assert np.any(g[max(0,l-120):l]>=cfg['grip_band'])
      if src=='tcp_contact':assert np.allclose(x,xy[l:h+1],atol=2e-4)
      flags['proxy_plans']+=1
     plans.append(dict(uid=uid,task=task,arm=a,pid=pid,source=src,ef=ef,lo=l,hi=h,issue=issue,until=until,issued=len(ii),object_now=len(cur),open_while_moving=len(overlap),open_t=int(overlap[0]) if len(overlap) else -1,moving=len(idx),open_motion=open_motion,ref_area=int((mask>0).sum()),distance=round(float(sep),2),overlap_start=issue==l,source_hint=bool(q.get('source_hint')),grip_evidence=bool(q.get('closed')),agreement=q.get('agreement',0),physical_scope=task in TASKS))
    # Start from measured close/open cycles, not saved segments. The central
    # width band excludes the ramp down / release and allows nonzero holds.
    for i,j in runs(g<cfg['grip_band']):
     if not i or j-i+1<5:continue
     band=np.abs(g[i:j+1]-np.median(g[i:j+1]))<=.05
     for left,right in runs(band):
      start=i+left;end=i+right
      if end-start<4:continue
      mv=np.flatnonzero(motion(xyz[start:end+1]))+start
      if len(mv)<3:continue
      l,h=int(mv[0]),int(mv[-1])+1
      if h-l<4 or not np.all(pv[l:h+1]) or norm(tcp[l:h+1]-tcp[l]).max()<8:continue
      if (norm(np.diff(xyz[l:h+1],axis=0))>cfg['jump_m']).any():continue
      evidence=[b for b in assocs if motion_support(b,a,l,h,tcp,tr)]
      strong=len(evidence)==1
      eligible[a][mv]=True
      if strong:armscan[a][mv]=True
      cc=Counter(now[mv])
      eef=mv[now[mv]=='EEF'];obj=mv[now[mv]=='OBJ']
      ef=evidence[0]['effect_id'] if strong else ''
      wrong=int((ref[obj]!=ef).sum()) if strong else 0
      intervals.append(dict(uid=uid,task=task,arm=a,lo=l,hi=h,close=i,grip=round(float(np.median(g[l:h+1])),3),move=len(mv),obj=cc['OBJ'],eef=cc['EEF'],off=cc['OFF'],conflict=int(((now[mv]=='OFF')&(w.quality.values[mv]=='Conflict')).sum()),strong=strong,ef=ef,wrong_ref=wrong,eef_t=int(eef[len(eef)//2]) if len(eef) else -1,physical_scope=task in TASKS))
   for use,tag in [(eligible,'stable'),(armscan,'strong')]:
    for cat in ('OBJ','EEF','OFF'):
     flags[tag+'_'+cat]=int(np.sum((use['left']&(armtypes['left']==cat))|(use['right']&(armtypes['right']==cat))))
    flags[tag]=int(np.sum(use['left']|use['right']))
   checks.append(dict(uid=uid,task=task,windows=n-1,**flags))
 return checks,plans,intervals

if __name__=='__main__':
 D.mkdir(parents=True,exist_ok=True)
 tasks=list(jobs())
 with ProcessPoolExecutor(2) as p:
  data=list(p.map(audit_task,tasks))
 for i,name in enumerate(['episodes','object_plans','transport']):
  df=pd.DataFrame([r for group in data for r in group[i]]).fillna(0)
  df.to_csv(D/(name+'.csv'),index=False)
  print(name,len(df),flush=True)
