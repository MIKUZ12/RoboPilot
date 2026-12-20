from .data import *
from .reader import episodes
from common import save
from v36_dataset import collate,issued,intersects_head
from robopilot.spatial import Layout,STATIC
from robopilot.motion import MotionEncoder
import json,sys,yaml
from collections import Counter
from itertools import islice
def check(row,s):
 assert bool(s['plan_present'].any())==(row['quality'] in ('Transition','Core'))
 assert tuple(s['action'].shape)==(32,80) and torch.isfinite(s['action']).all()
 assert s['future_gpm_target'].isfinite().all()
 assert not s['future_gpm_valid'][...,32:,:].any()
 assert not (s['future_gpm_target'][~s['future_gpm_valid']]!=0).any()
 assert s['reference_present'].any(1).tolist()==[row[a+'_reference_present'] for a in arms]
def trial(tab,full):
 counts=Counter();batch=[];keys=['action','action_mask','proprio','proprio_mask','video_mask','prompt']
 for r in episodes()[:35]:
  u=r['episode_uid'];z=tab[tab.episode_uid==u];n=len(z)
  ids=[0,n-1]
  for m in [z.left_segments==2,z.right_segments==2,(z.left_entity=='OBJECT')|(z.right_entity=='OBJECT'),z.quality=='Conflict',z.quality=='Core']:
   i=np.flatnonzero(m.to_numpy())
   if len(i):ids.append(i[len(i)//2])
  for i in set(ids):
   row=z.iloc[i].to_dict()
   raw=sample(row,False);check(row,raw);counts['native']+=1
   assert r['instruction'] in raw['prompt'],(r['instruction'],raw['prompt'])
   if full:
    cached=sample(row,True)
    for key in keys:
     a=raw[key];b=cached[key]
     assert torch.equal(a,b) if torch.is_tensor(a) else np.array_equal(a,b)
    assert torch.isfinite(cached['vae_latent']).all()
    counts['cached']+=1
   if len(batch)<8:batch.append(raw)
   if r['task_name'] in ('put_bottles_into_dustbin','fill_pen_holder') and (raw['entity_paths']<0).any():
    counts['extended']+=1
    if len(batch)<12:batch.append(raw)
 assert counts['extended']>0
 merged=collate(batch);layout=Layout.from_present(merged['entity_present'])
 assert tuple(layout.pack(merged['future_gpm_valid']).shape[1:])==(44,2,24,20)
 with torch.no_grad():
  y=MotionEncoder().eval()({k:merged[k] for k in STATIC},layout);assert y.isfinite().all()
 counts['motion_batch']=len(batch)
 return counts
def verify_all(tab):
 counts=Counter()
 for uid,group in tab.groupby('episode_uid',sort=False):
  sc,seq=side(uid)
  assert len(group)==sc.n-1 and np.array_equal(group.t,np.arange(sc.n-1))
  for ai,a in enumerate(arms):
   for pid,g in group[group[a+'_plan_id']>0].groupby(a+'_plan_id'):
    ix=[0,len(g)//2,len(g)-1];features=None
    for j in ix:
     row=g.iloc[j].to_dict();s=spatial(row,sc,seq)
     k=row[a+'_segments'];p=s['entity_paths'][ai,:k];val=s['point_present'][ai,:k]
     if not j:features=(p[val],s['reference_entities'][ai,:k],s['entity_types'][ai,:k])
     else:
      assert np.array_equal(p[val],features[0]) and np.array_equal(s['reference_entities'][ai,:k],features[1]) and np.array_equal(s['entity_types'][ai,:k],features[2])
     assert np.isfinite(s['future_gpm_target']).all()
     for bi,h in enumerate(cfg['anchors']):
      t=row['t']+h
      if t>=sc.n or (row[a+'_hold_cut'] and t>=row[a+'_until']):assert not s['future_gpm_valid'][bi,ai].any()
      if t>max(row[a+'_until']-1,row[a+'_goal']):assert not s['future_gpm_valid'][bi,ai,:k].any()
     counts['sampled_arms']+=1
    counts['issued_arms']+=1
    if ((features[0]<-.5)|(features[0]>=[319.5,255.5])).any():counts['offscreen_plans']+=1
 return counts
if __name__=='__main__':
 pilot='--pilot' in sys.argv
 root=D/('reports/pilot' if pilot else 'manifests')
 tab=pq.read_table(root/'windows.parquet').to_pandas()
 counts=trial(tab,not pilot)
 if pilot or '--all' in sys.argv:counts.update(verify_all(tab))
 if not pilot:
  for r in episodes():
   assert (D/'cache'/(r['episode_uid']+'.bf16')).stat().st_size==(r['episode_length']-1)*RECORD_BYTES
  ds=TrainingRows();opts=yaml.safe_load((D/'sep.yaml').read_text());sampler=WindowSampler(ds,opts['sampling'],0,24,4,350)
  order=list(sampler);counts['mixed_steps_per_epoch']=sampler.steps
  counts['cf_draws_rank0']=sum(i>=ds.base_len for i in order);counts['draws_rank0']=len(order)
  rows=[ds[i] for i in [0,ds.base_len-1,ds.base_len,len(ds)-1,*order[:4]]]
  # Same separation as RoboPilot.prepare: stack latents directly, pad only spatial fields.
  cache=torch.stack([s['vae_latent'] for s in rows])
  assert cache.shape==(len(rows),*SHAPE) and torch.isfinite(cache).all()
  batch=collate([{k:s[k] for k in (*STATIC,'future_gpm_target','future_gpm_valid')} for s in rows])
  Layout.from_present(batch['entity_present']).pack(batch['future_gpm_target'])
  counts['cf_expected_percent']=100*sum((ix>=ds.base_len).mean()*p for ix,p in sampler.groups)
 print(dict(counts));save(root/'smoke.json',counts)
