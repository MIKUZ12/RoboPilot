from .data import *
from .reader import episodes
from .events import tracks
from intent import classify
from build import curve
from common import writepq,save
from collections import Counter
import sys
def one(row):
 uid=row['episode_uid'];task=row['task_name'];n=row['episode_length']
 sc,seq=side(uid)
 with np.load(D/'annotations'/(uid+'.npz')) as z:raw=tracks(z)
 masks={ef:np.zeros(n,bool) for ef in sc.labels}
 for k in sc.masks:
  ef,t=k.split('_');masks[ef][int(t)]=True
 def lifetime(arm,fields,info):
  ids=fields['plan_id'];goal=fields['goal'];end=fields['until'];g=raw[arm][2]
  cut=(ids>0)&(end-goal>cfg['support_rest']);fields['hold_cut']=cut.copy()
  for pid in np.unique(ids[cut]):
   ix=np.flatnonzero(ids==pid);i=ix[0];h=int(goal[i]);stop=int(end[i]);k=h+cfg['support_rest']
   assert (info['role'][h:stop]=='hold').all()
   end[ix]=k
   info['reason'][k:stop]='retired_hold'
   info['role'][k:stop]=np.where(g[k:stop]<cfg['grip_band'],'static_support','stationary_hold')
   for name,x in fields.items():x[k:stop]='NONE' if name=='entity' else 0
 w,m=classify(uid,task,n,raw,seq,sc.pm,masks,None,curve,lifetime=lifetime)
 for arm in arms:
  a=arm+'_';seen=set();ids=w[a+'plan_id'].to_numpy()
  ref=w[a+'reference_present'].to_numpy().copy()
  for pid in sorted(set(ids)-{0}):
   v=seq[pid-1];ix=np.flatnonzero(ids==pid)
   assert len(set(w[a+'issue'].to_numpy()[ix]))==1
   if w[a+'segments'][int(ix[0])].as_py()==2:v=seq[v['next_id']-1]
   if v['source']!='grasp_center':continue
   key=(v['close'],v['last'],v['instance'])
   if key in seen:ref[ix]=False
   seen.add(key)
   if ref[ix].any():
    t=v['reference_frame']
    assert masks[v['reference']][t] and 0<=t<=w[a+'issue'][int(ix[0])].as_py()
  w=w.set_column(w.column_names.index(a+'reference_present'),a+'reference_present',pa.array(ref))
 for c in ['physical','reviewed','refined']:w=w.append_column(c,pa.array([True,False,True][['physical','reviewed','refined'].index(c)] for _ in range(n-1)))
 assert len(w)==len(m)==n-1
 assert all(np.array_equal(w[k].to_numpy(),m[k].to_numpy()) for k in ['t','quality','episode_uid'])
 return w,m,[dict(episode_uid=uid,task_name=task,**s) for s in seq]
if __name__=='__main__':
 import pandas as pd
 from concurrent.futures import ProcessPoolExecutor
 rows=episodes()
 assert len(rows)==2500
 with ProcessPoolExecutor(8) as pool:parts=list(pool.map(one,rows))
 w,m,s=zip(*parts)
 tab=pa.concat_tables(w);meta=pa.concat_tables(m)
 seg=pd.DataFrame([v for r in s for v in r]);root=D/'manifests';root.mkdir(exist_ok=True)
 writepq(root/'windows.parquet',tab);writepq(root/'sampling_metadata.parquet',meta);writepq(root/'segments.parquet',pa.Table.from_pandas(seg,preserve_index=False))
 x=tab.to_pandas()
 x['object']=(x.left_segments==2)|(x.right_segments==2)|(x.left_entity=='OBJECT')|(x.right_entity=='OBJECT')
 x['reference']=x.left_reference_present|x.right_reference_present
 x['guided']=x.quality.isin(['Core','Transition'])
 x['paired']=(x.left_segments==2)|(x.right_segments==2)
 assert (x.guided==((x.left_plan_id>0)|(x.right_plan_id>0))).all()
 g=x.groupby('task_name')
 res=g[['guided','object','reference','paired']].sum().join(g.size().rename('windows')).join(pd.crosstab(x.task_name,x.quality))
 res['coverage']=res.guided/res.windows;res.to_csv(root/'coverage.csv')
 print(res.sum(numeric_only=True).drop('coverage').to_dict())
 save(root/'split_manifest.json',dict(train=[r['episode_uid'] for r in rows],val=[]))
