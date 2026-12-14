"""Boundary-specific checks for V3.7 long supports. Read only the original and revised manifests."""
from hold37 import PEN,PRE,MAN,REPORT,LIMIT,cfg,arms,save,np,pd
from dataset37 import inputs,RefinedDataset,NATIVE,task_reader,torch
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

def boundary(chunk):
 checks=Counter()
 for uid,rows in chunk:
  ix=index[uid]
  for v in rows.itertuples():
   arm=v.arm;i=arms.index(arm);k=arm+'_'
   a=old[k+'plan_id'].values[ix];z=new[k+'plan_id'].values[ix]
   assert v.until==v.goal+LIMIT
   kept=np.flatnonzero(z==v.plan);dropped=np.flatnonzero((a==v.plan)&(z==0))
   assert len(dropped)==v.removed and (dropped>=v.until).all()
   if len(kept):
    checks['plans_with_input']+=1
    # Latest active query and the first anchor crossing expiry.
    for t in np.unique([kept[-1],kept[np.argmin(abs(kept-(v.until-16)))]]):
     r=new.iloc[ix[t]].to_dict();x=inputs(r)
     assert r[k+'hold_cut'] and r[k+'until']==v.until
     for j,h in enumerate(cfg['anchors']):
      if t+h>=v.until:
       assert not x['future_gpm_valid'][j,i].any() and not x['future_gpm_target'][j,i].any()
       checks['retired_anchor_checks']+=1
   if len(dropped):
    for t in np.unique([dropped[0],dropped[-1]]):
     r=new.iloc[ix[t]].to_dict();x=inputs(r)
     assert not x['plan_present'][i] and not x['entity_types'][i].any()
     assert not x['reference_present'][i].any() and not x['reference_entities'][i].any()
     assert not x['entity_plans'][i].any() and not x['future_gpm_valid'][:,i].any()
     assert not x['future_gpm_target'][:,i].any()
     checks['retired_row_checks']+=1
     if x['plan_present'][1-i]:
      base=old.iloc[ix[t]].to_dict()
      # Isolate the hold edit from the separate reference retirement policy.
      other=arms[1-i]+'_reference_present'
      assert not r[other] or base[other]
      base[other]=r[other]
      y=inputs(base)
      for field in ['entity_plans','reference_entities','entity_types','reference_present']:
       for slot in np.flatnonzero(x['entity_present'][1-i]):
        assert np.array_equal(y[field][1-i,slot],x[field][1-i,slot])
      checks['other_arm_unchanged']+=1
 return checks

if __name__=='__main__':
 old,new=[pd.read_parquet(p/'windows.parquet') for p in (PRE,MAN)]
 index=new.groupby('episode_uid',sort=False).indices
 events=pd.read_csv(REPORT/'hold_intervals.csv')
 groups=list(events.groupby('uid',sort=False))
 with ProcessPoolExecutor(2) as pool:
  checks=sum(pool.map(boundary,[groups[i:i+24] for i in range(0,len(groups),24)]),Counter())
 ds=RefinedDataset()
 idx=ds.table.select(['episode_uid','t']).to_pandas().groupby('episode_uid').indices
 for uid,t in [(PEN,t) for t in (104,115,118,119,134,135,189,295,296,410,835,836,845)]:
  row=new.iloc[index[uid][t]].to_dict();sample=ds[int(idx[uid][t])]
  reader,lookup=task_reader(row['task_name'])
  native=reader._build_sample(lookup[uid.split('__')[-1]],t)
  for name in NATIVE:
   if torch.is_tensor(native[name]):assert torch.equal(sample[name],native[name])
   elif name=='video':assert all(np.array_equal(a,b) for a,b in zip(sample[name],native[name],strict=True))
   else:assert np.array_equal(sample[name],native[name])
  assert sample['plan_present'][0].item()==(t<135 or t>=836)
  if 135<=t<836:assert not sample['future_gpm_valid'][:,0].any()
  if t==115:
   assert sample['future_gpm_valid'][0,0,0].any() and not sample['future_gpm_valid'][1,0].any()
  checks['pen_native_samples']+=1
 save(REPORT/'hold_checks.json',dict(checks));print(checks)
