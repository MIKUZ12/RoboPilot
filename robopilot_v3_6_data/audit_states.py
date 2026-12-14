"""Compute the two anchor states without rasterizing 1.85M overlapping samples."""
from build import *
import pandas as pd

def audit(task):
 tab=pq.read_table(O/'state'/task/'windows.parquet').to_pandas()
 totals={h:Counter() for h in cfg['anchors']}
 for uid,group in tab.groupby('episode_uid',sort=False):
  w={k:g.to_numpy() for k,g in group.items()}
  seq=sequence(uid)
  n=len(group)+1;raw=record(uid);masks=mask_index(uid,n,seq)
  active=(w['left_plan_id']+w['right_plan_id'])>0
  states={h:np.zeros((4,n-1),bool) for h in cfg['anchors']}
  with np.load(V/'annotations'/uid/'progress.npz') as src:
   pm=ChainMap(delta(uid),src)
   for a in arms:
    k=a+'_';ids=w[k+'plan_id'];xy,_,_,pv=raw[a]
    for pid in np.unique(ids[ids>0]):
     ii=np.where(ids==pid)[0];s=seq[pid-1];items=[s]
     if w[k+'segments'][ii[0]]==2:items.append(seq[s['next_id']-1])
     for col in ('issue','until','segments','goal','reference_present'):
      assert np.all(w[k+col][ii]==w[k+col][ii[0]]),(uid,a,pid,col)
     for j,b in enumerate(items):
      obj=b['kind']=='OBJECT';l=max(int(w[k+'issue'][ii[0]]),b['lo']);end=b['hi']
      if obj:
       x,v=curve(pm,b)
       assert masks[b['reference']][w[k+'issue'][ii[0]]]
      else:x,v=xy[l:end+1],pv[l:end+1]
      far=np.flatnonzero((norm(x-x[-1])>cfg['rdp_px'])|~v.astype(bool));arrival=l+int(far[-1])+1 if len(far) else end
      for h,(moving,goal,seen,live) in states.items():
       t=ii[ii+h<n];f=t+h
       current=(f<w[k+'until'][t])|(f<=w[k+'goal'][t]);live[t]|=current
       valid=v[(f-l).clip(0,len(v)-1)].astype(bool)
       moving[t]|=current&(f<arrival)&valid
       goal[t]|=current&(f>=arrival)
       if obj:seen[t]|=(f>=l)&valid&masks[b['reference']][f]
       else:seen[t]|=pv[f].astype(bool)&((f<items[-1]['lo']) if len(items)==2 else True)
  for h,(moving,goal,seen,live) in states.items():
   take=active&(w['t']+h<n);c=totals[h]
   for name,bit in dict(in_episode=take,any_path=moving,any_goal=goal,goal_only=goal&~moving,
                        unknown_path=live&~moving&~goal,expired=~live,entity_visible=seen,
                        expired_entity_only=~live&seen,all_masked=~moving&~goal&~seen).items():
    c[name]+=int((bit&take).sum())
 return [dict(task=task,anchor=h,**v) for h,v in totals.items()]
if __name__=='__main__':
 with ProcessPoolExecutor(2) as p:rows=[r for g in p.map(audit,jobs()) for r in g]
 df=pd.DataFrame(rows);df.to_csv(O/'reports/anchor_states.csv',index=False)
 total=df.drop(columns='task').groupby('anchor').sum()
 assert (total.in_episode==total.any_path+total.goal_only+total.unknown_path+total.expired).all()
 print(total.T)
