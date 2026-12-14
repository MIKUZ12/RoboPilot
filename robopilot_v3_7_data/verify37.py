"""Check V3.7 changed plans, including the native samples and training-only perturbation."""
from dataset37 import *
from build37 import REPORT,BASE
from dynamic import record
import pandas as pd,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

def batch_check(chunk):
 counts=Counter()
 for uid,group in chunk:
  first=group.iloc[0];idx=byuid[uid]
  r=table.iloc[idx[0]].to_dict()
  sc,seq=read(*key(r));raw=record(uid)
  for ev in group.itertuples():
   arm=ev.arm;i=arms.index(arm);k=arm+'_';s=seq[ev.id-1]
   assert s['arm']==arm and s['source']=='grasp_center' and s['id']==ev.id
   a,b=s['lo'],s['hi'];xy,xyz,g,pv=raw[arm]
   assert 0<s['close']<=a<b<=s['last'] and g[s['close']-1]>=cfg['grip_band']
   assert pv[a:b+1].all() and np.all(g[a:b+1]<cfg['grip_band'])
   assert np.array_equal(sc.pm[s['sid']+'_curve_dense'],xy[a:b+1])
   assert all(a<=f<=b for f in s['mask_frames'])
   if ev.reference_frame>=0:
    assert sc.segment_mask(s,s['reference_frame']).any()
   ids=table[k+'plan_id'].values[idx]
   match=ids==s['id']
   for u in seq:
    if u['next_id']==s['id']:match|=(ids==u['id'])&(table[k+'segments'].values[idx]==2)
   ii=idx[match];assert len(ii)==ev.issued
   if not len(ii):counts['not_issued']+=1;continue
   counts['issued_segments']+=1
   assert np.all(table[k+'until'].values[ii]<=s['last']+1)
   assert np.all(table.t.values[ii]<=s['last'])
   assert np.all(table[k+'issue'].values[ii]>=ev.reference_frame)
   counts['issued_arm_windows']+=len(ii)
   counts['paired_windows']+=int(np.sum(table[k+'segments'].values[ii]==2))
   ref=None
   for pos in np.unique(ii[[0,len(ii)//2,-1]]):
    row=table.iloc[pos].to_dict()
    x=inputs(row);slot=row[k+'segments']-1
    assert x['entity_types'][i,slot]==2 and x['reference_present'][i,slot]==row[k+'reference_present']
    if row[k+'reference_present']:assert ev.reference_frame>=0
    const=(x['entity_plans'][i,slot],x['reference_entities'][i,slot])
    if ref is not None:assert all(np.array_equal(v,y) for v,y in zip(const,ref))
    ref=const
    valid=x['future_gpm_valid'];target=x['future_gpm_target']
    assert np.isfinite(target).all() and not target[~valid].any() and not valid[...,32:,:].any()
    for j,h in enumerate(cfg['anchors']):
     f=row['t']+h
     expected=f<sc.n and f<=max(row[k+'goal'],row[k+'until']-1)
     assert valid[j,i,slot].any()==expected
     if f>=a:
      seen=f in s['mask_frames']
      assert valid[j,i,-1].any()==seen
      if f<=b and not seen:counts['path_without_mask']+=1
      if f>b:counts['after_end']+=1
    counts['spatial_samples']+=1
 return counts

def run():
 global table,byuid
 table=pd.read_parquet(MAN/'windows.parquet')
 byuid=table.groupby('episode_uid').indices
 events=pd.read_csv(REPORT/'segments.csv')
 groups=list(events.groupby('uid',sort=False))
 # Sets of episodes keep cache locality without rereading the full window index.
 with ProcessPoolExecutor(2) as pool:
  counts=sum(pool.map(batch_check,[groups[i:i+24] for i in range(0,len(groups),24)]),Counter())
 print(counts,flush=True)
 native_check(counts,events)

def native_check(counts,events):
 ds=RefinedDataset('train')
 ix=ds.table.select(['episode_uid','t']).to_pandas().groupby('episode_uid').indices
 tasks=set();samples=[]
 for ev in events[events.issued>0].sort_values('issued',ascending=False).drop_duplicates(['task','arm']).itertuples():
  if ev.uid not in ix:continue
  rows=table.iloc[byuid[ev.uid]];k=ev.arm+'_'
  seq=segments(*key(rows.iloc[0].to_dict()))
  paired=[s['id'] for s in seq if s['next_id']==ev.id]
  z=rows[(rows[k+'plan_id']==ev.id)|(rows[k+'plan_id'].isin(paired)&(rows[k+'segments']==2))]
  if z.empty:continue
  row=z.iloc[0].to_dict();end=z.iloc[-1].to_dict()
  x=inputs(row);aug=dict(C['augmentation'],enabled=True);y=inputs(row,aug,1);later=inputs(end,aug,1)
  for field in ('reference_entities','entity_types','reference_present','future_gpm_target','future_gpm_valid'):
   assert np.array_equal(x[field],y[field])
  i=arms.index(ev.arm)
  j=int(row[k+'segments'])-1
  def path(o):return o['entity_paths'][i,j][o['point_present'][i,j]]
  assert np.array_equal(path(y),path(later))
  assert np.array_equal(path(y)[[0,-1]],path(x)[[0,-1]])
  counts['augmentation_change']+=int(not np.array_equal(path(x),path(y)))
  ds.set_epoch(1);sample=ds[int(ix[ev.uid][row['t']])]
  assert np.array_equal(x['entity_plans'],sample['entity_plans'].numpy())
  reader,lookup=task_reader(ev.task)
  raw=reader._build_sample(lookup[ev.uid.split('__')[-1]],row['t'])
  for name in NATIVE:
   if torch.is_tensor(sample[name]):assert torch.equal(sample[name],raw[name]),name
   elif name=='video':assert all(np.array_equal(a,b) for a,b in zip(sample[name],raw[name],strict=True))
   else:assert np.array_equal(sample[name],raw[name]),name
  assert tuple(sample['action'].shape)==(32,80)
  counts['native_rows']+=1;tasks.add(ev.task)
  if len(samples)<4:samples.append(sample)
 collate(samples)
 counts['native_tasks']=len(tasks)
 (REPORT/'checks.json').write_text(json.dumps(dict(counts),indent=2))
 print(counts)
if __name__=='__main__':run()
