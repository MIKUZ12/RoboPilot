"""Check only changed arms, native examples and the opt-in loader."""
from v36_dataset import *
from collections import Counter
import pandas as pd
import json
D=PHYSICAL/'reports'
def check():
 ds=PhysicalDataset()
 frame=ds.table.to_pandas()
 starts=frame.groupby('episode_uid',sort=False).size()
 starts=(starts.cumsum()-starts).to_dict()
 summary=Counter();modes=set();sampled=set()
 for uid,group in frame[frame.physical].groupby('episode_uid',sort=False):
  sc=side(uid,True);seq=spec(uid,True)
  for arm in arms:
   a=arms.index(arm)
   for pid,rows in group.groupby(arm+'_plan_id'):
    if pid==0:continue
    seg=seq[pid-1];mode=seg['source']
    if mode not in GRASP_SOURCES:continue
    for key in ('issue','goal','until','segments','reference_present'):
     assert rows[arm+'_'+key].nunique()==1
    assert rows[arm+'_reference_present'].all() and rows[arm+'_entity'].eq('OBJECT').all()
    assert rows[arm+'_issue'].iloc[0]==seg['lo'] and rows[arm+'_goal'].iloc[0]==seg['hi']
    summary['effective_plans']+=1;summary['arm_windows']+=len(rows)
    states=None
    for index in sorted(set([0,len(rows)//2,len(rows)-1])):
     r=rows.iloc[index].to_dict();t=r['t'];task=r['task_name']
     x=spatial(r)
     assert x['entity_types'][a,0]==2 and x['reference_entities'][a,0].any()
     y=x['future_gpm_target'];v=x['future_gpm_valid']
     assert np.isfinite(y).all() and not y[~v].any() and not v[...,32:,:].any()
     now=(x['entity_plans'][a,0],x['reference_entities'][a,0])
     if states is None:states=now
     else:assert all(np.array_equal(x,y) for x,y in zip(now,states))
     for i,h in enumerate(cfg['anchors']):
      f=t+h;active=f<sc.n and f<r[arm+'_until']
      assert v[i,a,0].any()==active
      observed=f<=seg['hi'] and sc.mask(seg['reference'],f) is not None
      assert v[i,a,-1].any()==observed
      if active and not observed:summary['path_without_mask']+=1
      if not active:summary['retired_or_padded']+=1
     if (task,mode) not in sampled or (uid.endswith('0000000') and task in ('deposit_coin','fasten_screws')):
      idx=int(starts[uid]+t);sample=ds[idx]
      assert torch.equal(sample['entity_types'],torch.from_numpy(x['entity_types']))
      ds0,lookup=task_reader(task);raw=ds0._build_sample(lookup[uid.split('__')[-1]],t)
      for k in NATIVE:
       if torch.is_tensor(sample[k]):assert torch.equal(sample[k],raw[k]),k
       elif k=='video':assert all(np.array_equal(u,v) for u,v in zip(sample[k],raw[k],strict=True))
       else:assert np.array_equal(sample[k],raw[k]),k
      assert tuple(sample['action'].shape)==(32,80)
      sampled.add((task,mode));modes.add(mode);summary['native_rows']+=1
     summary['spatial_rows']+=1
 assert modes==set(GRASP_SOURCES)
 summary['tasks']=len({t for t,m in sampled})
 (D/'checks.json').write_text(json.dumps(dict(summary),indent=2))
 print(summary)
if __name__=='__main__':check()
