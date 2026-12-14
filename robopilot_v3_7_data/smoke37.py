"""Exercise mixed-entity batches with the actual native Reader and joint GPM layout."""
from dataset37 import *
from build37 import REPORT
from robopilot.spatial import Layout
import pandas as pd,json
def smoke():
 ds=RefinedDataset(augment=True)
 rows=ds.table.to_pandas()
 idx=rows.groupby('episode_uid').indices
 s=pd.read_csv(REPORT/'segments.csv')
 stats={}
 samples=[]
 for mode,cond in [('paired',s.paired),('no_reference',s.reference_frame.lt(0)),('single',~s.paired&s.reference_frame.ge(0))]:
  for v in s[cond&(s.issued>0)].itertuples():
   if v.uid not in idx:continue
   sel=rows.iloc[idx[v.uid]];k=v.arm+'_';a=arms.index(v.arm)
   sel=sel[(sel[k+'goal']==v.hi)&(sel[k+'segments']==1+int(v.paired))&(sel[k+'plan_id']>0)]
   if v.paired:sel=sel[sel.t<v.lo]
   if sel.empty:continue
   row=sel.iloc[0].to_dict();i=sel.index[0]
   raw=inputs(row)
   ds.set_epoch(3);first=ds[i];ds.set_epoch(4);other=ds[i]
   if v.paired:assert first['entity_types'][a,:2].tolist()==[1,2] and v.reference_frame<=row['t']<v.lo
   if mode=='no_reference':assert not first['reference_present'][a].any() and first['entity_types'][a,0]==2
   for k in ['future_gpm_target','future_gpm_valid','reference_entities','entity_types']:
    assert np.array_equal(raw[k],first[k].numpy()) and torch.equal(first[k],other[k])
   assert torch.equal(first['action_mask'],other['action_mask']) and torch.equal(first['action'],other['action'])
   samples.append(first);stats[mode]=[v.uid,int(row['t'])];break
 for quality in ('Conflict','NoGuidance'):
  item=ds[int(np.flatnonzero(rows.quality==quality)[0])]
  assert not item['entity_present'].any() and not item['future_gpm_valid'].any()
  assert item['action_mask'].any()
  samples.append(item)
 assert len(samples)==5
 batch=collate(samples);layout=Layout.from_present(batch['entity_present'])
 y=layout.pack(batch['future_gpm_target']);ok=layout.pack(batch['future_gpm_valid'])
 assert torch.isfinite(y).all() and not y[~ok].any()
 stats.update(shape=list(y.shape),action=list(batch['action'].shape))
 (REPORT/'mixed_batch.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':smoke()
