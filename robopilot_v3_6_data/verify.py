from v36_dataset import *
from robopilot.spatial import Layout,fold,unfold
from collections import Counter
import pandas as pd
def verify():
 ds=DynamicDataset()
 w=ds.table.to_pandas()
 # Each effective task, all quality classes, joint OBJECT and both sides of contact.
 ids=[]
 for r in pd.read_csv(O/'reports/visualizations/samples.csv').itertuples():
  ids.append((r.episode_uid,r.t))
 clean=pd.read_csv(O/'reports/clean_plans.csv')
 for _,g in clean[(clean['size']>0)&clean.uid.isin(w.episode_uid.unique())].groupby('task'):
  r=g.loc[g['size'].idxmax()]
  ids.extend([(r.uid,int(r['min'])),(r.uid,int(r['max']))])
 for t in (2,28,35,44,87,103,119,146,189,198,212,230,237,275,282,299):
  ids.append(('fold_clothes__episode_0000000',t))
 for task,t in [('fill_pen_holder',437),('fold_clothes',19),('stack_bowls',68),('cover_blocks',1),('cover_blocks',38),('stack_bowls',1),('stack_bowls',164),('build_tower',207)]:
  ids.append((task+'__episode_0000000',t))
 for _,z in w.groupby('quality'):
  r=z.iloc[0];ids.append((r.episode_uid,r.t))
 key=w.groupby('episode_uid',sort=False).size().cumsum()
 loc=(key-w.groupby('episode_uid',sort=False).size()).to_dict()
 summary=Counter();batch=[];tasks=set();quality=Counter()
 for uid,t in sorted(set(ids)):
  idx=loc[uid]+t;r=w.iloc[idx].to_dict()
  assert uid==r['episode_uid'] and t==r['t']
  task=r['task_name'];tasks.add(task);quality[r['quality']]+=1
  s=ds[idx];reader,lookup=task_reader(task)
  raw=reader._build_sample(lookup[uid.split('__')[-1]],t)
  for k in NATIVE:
   if torch.is_tensor(s[k]):assert torch.equal(s[k],raw[k]),k
   elif k=='video':
    assert len(s[k])==len(raw[k]) and all(np.array_equal(i,j) for i,j in zip(s[k],raw[k]))
   else:assert np.array_equal(s[k],raw[k]),k
  assert tuple(s['action'].shape)==(32,80)
  assert set(s)==set(NATIVE)|{'entity_plans','entity_paths','point_present','entity_types','entity_present','plan_present','reference_entities','reference_present','reference_ids','future_gpm_target','future_gpm_valid'}
  y=s['future_gpm_target'];v=s['future_gpm_valid']
  assert torch.isfinite(y).all() and not y[~v].any() and not v[...,32:,:].any()
  if r['quality'] in ('Conflict','NoGuidance'):
   assert not s['entity_present'].any() and not v.any()
  sc=side(uid)
  for i,arm in enumerate(issued(r)):
   assert len(arm)==int(s['entity_present'][i].sum())
   if not arm:assert not v[:,i].any()
   if len(arm)==2:summary['paired_arms']+=1
   for j,b in enumerate(arm):
    a=arms[i]
    pts=s['entity_paths'][i,j][s['point_present'][i,j]].numpy()
    if b['kind']=='OBJECT':
     assert s['reference_present'][i,j]
     ref=sc.mask(b['reference'],r[a+'_issue'])
     assert np.allclose(s['reference_entities'][i,j].numpy(),cv2.resize(ref.astype('f')/255,(320,256),interpolation=cv2.INTER_AREA))
     x,_=curve(sc.pm,b);x=x[max(0,r[a+'_issue']-b['lo']):]
     summary['object_paths']+=1
     if b['source'] in ('verified_track','mallet_tip'):
      summary[b['source']]+=1
      assert b['ref_start']==r[a+'_issue'] and ref.any()
    else:
     x=sc.xy[a][r[a+'_issue']:b['hi']+1];summary['eef_paths']+=1
    assert np.allclose(pts[[0,-1]],x[[0,-1]])
    for n,h in enumerate(cfg['anchors']):
     f=t+h
     if f>=sc.n:assert not v[n].any()
     elif f>max(r[a+'_goal'],r[a+'_until']-1):
      assert not v[n,i,j].any()
      summary['retired_slot_anchors']+=1
     elif f>=b['hi']:
      assert v[n,i,j,:32].all() and np.allclose(y[n,i,j,:32].numpy(),line(pts[-1:]))
      summary['goal_slot_anchors']+=1
     elif f<=b['lo']:
      assert torch.equal(s['entity_plans'][i,j],y[n,i,j])
      summary['pending_slot_anchors']+=1
     elif v[n,i,j].any():
      assert y[n,i,j].any()
      summary['ongoing_slot_anchors']+=1
   if arm:
    earlier=dict(r,t=r[arms[i]+'_issue'])
    earlier[arms[1-i]+'_plan_id']=0
    check=spatial(earlier)
    for key in ('entity_plans','entity_types','reference_entities','reference_ids','reference_present'):
     assert np.array_equal(s[key][i,:len(arm)].numpy(),check[key][i,:len(arm)])
    if t>earlier['t']:summary['stable_repeat_arms']+=1
    if arm[-1]['kind']=='OBJECT':
     for n,h in enumerate(cfg['anchors']):
      if t+h>=arm[-1]['hi'] and v[n,i,-1].any():
       mask=sc.mask(arm[-1]['reference'],t+h)
       assert np.allclose(y[n,i,-1,:32].numpy(),cv2.resize(mask.astype('f')/255,(40,32),interpolation=cv2.INTER_AREA))
       summary['observed_post_object']+=1
  items=list(issued(r))
  if all(items) and items[0][-1]['kind']==items[1][-1]['kind']=='OBJECT' and items[0][-1]['reference']==items[1][-1]['reference']:
   i,j=[len(a)-1 for a in items]
   assert torch.equal(y[:,0,i],y[:,1,j]) and torch.equal(v[:,0,i],v[:,1,j])
   summary['shared_object_windows']+=1
  batch.append(s)
  if len(batch)==6 or (uid,t)==max(ids):
   data=collate(batch);layout=Layout.from_present(data['entity_present'])
   for k in ('future_gpm_target','future_gpm_valid'):
    b=layout.pack(data[k]);assert b.shape[1:]==(44,2,24,20)
    assert torch.equal(fold(unfold(b)),b)
   batch=[]
  summary['native_rows']+=1
 assert len(tasks)==35 and len(quality)==4 and summary['shared_object_windows']>0
 res=dict(summary,tasks=len(tasks),quality=dict(quality))
 print(res)
 (O/'reports/loader_checks.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':verify()
