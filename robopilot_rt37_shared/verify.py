from .data import *
from .reader import episodes,MAN,ROOT,pixels
from .events import tcp
from common import save
from robopilot.spatial import Layout,STATIC
from robopilot.motion import MotionEncoder
from robopilot import preencode as pre
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json,yaml,h5py,random
from scipy.spatial.transform import Rotation
def check(row,s):
 assert bool(s['plan_present'].any())==(row['quality'] in ('Transition','Core'))
 assert tuple(s['action'].shape)==(32,80) and torch.isfinite(s['action']).all()
 assert s['future_gpm_target'].isfinite().all()
 assert not s['future_gpm_valid'][...,32:,:].any()
 assert not (s['future_gpm_target'][~s['future_gpm_valid']]!=0).any()
 assert s['reference_present'].any(1).tolist()==[row[a+'_reference_present'] for a in arms]
from v36_dataset import issued
def per_episode(rows):
 counts=Counter()
 for group in rows:
  uid=group['episode_uid'][0].as_py()
  sc,seq=side(uid)
  assert len(group)==sc.n-1 and np.array_equal(group['t'].to_numpy(),np.arange(sc.n-1))
  for ai,a in enumerate(arms):
   ids=group[a+'_plan_id'].to_numpy()
   for pid in set(ids)-{0}:
    idx=np.flatnonzero(ids==pid);features=None
    for j in sorted(set([int(idx[0]),int(idx[len(idx)//2]),int(idx[-1])])):
     row=group.slice(j,1).to_pylist()[0];s=spatial(row,sc,seq)
     k=row[a+'_segments'];p=s['entity_paths'][ai,:k];val=s['point_present'][ai,:k]
     x=(p[val],s['reference_entities'][ai,:k],s['entity_types'][ai,:k])
     if features is None:features=x
     else:assert all(np.array_equal(b,c) for b,c in zip(features,x))
     assert np.isfinite(x[0]).all() and np.isfinite(s['future_gpm_target']).all()
     assert s['reference_present'][ai].any()==row[a+'_reference_present']
     if row[a+'_reference_present']:
      plan=list(issued(row,seq))[ai][-1];assert 0<=plan['reference_frame']<=row[a+'_issue']<=j
     for bi,h in enumerate(cfg['anchors']):
      t=j+h
      if t>=sc.n or (row[a+'_hold_cut'] and t>=row[a+'_until']):assert not s['future_gpm_valid'][bi,ai].any()
      if t>max(row[a+'_until']-1,row[a+'_goal']):assert not s['future_gpm_valid'][bi,ai,:k].any()
     counts['arm_checks']+=1
    counts['issued_arm_plans']+=1
    if ((features[0]<-.5)|(features[0]>=[319.5,255.5])).any():counts['offscreen_plans']+=1
 return counts
def chunks(rows):
 for i in range(0,len(rows),20):yield rows[i:i+20]
def check_file(ep):
 uid=ep['episode_uid']
 root=D/'cache'/(uid+'.bf16')
 data=root.read_bytes()
 count=ep['episode_length']-1
 assert len(data)==count*RECORD_BYTES,(uid,'truncated')
 # In bfloat16 Inf/NaN have all 8 exponent bits set. Detect zero-filled records too.
 b=np.frombuffer(data,dtype='<u2').reshape(count,-1)
 high=np.bitwise_and(b,0x7f80).max(axis=1)
 assert (high<0x7f80).all() and (high>0).all(),(uid,'bad VAE record')
 state=np.load(D/'states'/(uid+'.npy'))
 assert state.shape==(count+1,80) and np.isfinite(state).all(),uid
 labels=load(D/'states'/(uid+'.json'))
 assert labels==load(Path(ep['instruction_file']))['seen']
 files=[D/'states'/(uid+'.npy'),D/'states'/(uid+'.json'),D/'annotations'/(uid+'.npz'),D/'annotations'/(uid+'.json')]
 return dict(uid=uid,rows=count,vae_sha256=hashlib.sha256(data).hexdigest(),
             sidecars={f.relative_to(D).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
def main():
 from .fast import fast
 torch.set_num_threads(1)
 ds=TrainingRows();n=0;groups=[];representative=[];counts=Counter()
 for ep in episodes():
  u=ep['episode_uid'];m=ep['episode_length']-1
  tab=ds.table.slice(n,m).combine_chunks()
  assert set(tab['episode_uid'].to_pylist())=={u}
  assert (D/'cache'/(u+'.bf16')).stat().st_size==m*RECORD_BYTES
  counts['bytes_vae']+=m*RECORD_BYTES
  counts['frames']+=m+1
  counts['bytes_hdf5']+=ep['bytes']
  counts['episodes']+=1
  counts.update(load(D/'annotations'/(u+'.json'))['checks'])
  if u.endswith('__episode0'):representative.append((ep,tab))
  groups.append(tab);n+=m
 assert len(ds)==n and len(representative)==50 and len(groups)==2500
 counts['windows']=n
 with ProcessPoolExecutor(8) as pool:
  for result in pool.map(per_episode,chunks(groups)):counts.update(result)
  file_info=list(pool.map(check_file,episodes(),chunksize=2))
 assert sum(d['rows'] for d in file_info)==n
 save(MAN/'cache_sha256.json',file_info)
 counts['checked_vae_records']=n
 print('spatial',counts,flush=True)
 batch={}
 for ep,tab in representative:
  u=ep['episode_uid'];m=len(tab);sets=[0,m//2,m-1]
  for key,value in [('left_segments',2),('right_segments',2),('quality','Conflict'),('quality','NoGuidance'),('quality','Core')]:
   q=np.flatnonzero(tab[key].to_numpy()==value)
   if len(q):sets.append(int(q[len(q)//2]))
  prompts=load(Path(ep['instruction_file']))['seen']
  r,lookup=reader(ep['task_name'])
  ix=lookup['episode0']
  with h5py.File(ep['episode_path']) as f:
   true=r._read_raw_actions(f,0,m+1)
   with np.load(D/'annotations'/(u+'.npz')) as z:
    for a in arms:
     poses=f['endpose/'+a+'_endpose'][:]
     pos=poses[:,:3]+Rotation.from_quat(poses[:,[4,5,6,3]]).apply([.12,0,0])
     np.testing.assert_allclose(pos,z[a+'_tcp_3d'],atol=1e-7)
     counts['tcp_points']+=len(pos)
  for i in sorted(set(sets)):
   row=tab.slice(i,1).to_pylist()[0]
   random.seed(i);raw=sample(row,False);check(row,raw)
   random.seed(i);cached=sample(row,True);check(row,cached)
   random.seed(i);local=fast(row)
   assert set(local)==set(cached)
   for name,v in local.items():
    assert (torch.equal(v,cached[name]) if torch.is_tensor(v) else v==cached[name]),(u,i,name)
   counts['staged_pairs']+=1
   assert any(x in raw['prompt'] for x in prompts)
   for key in cached:
    if key=='vae_latent':continue
    x,y=raw[key],cached[key]
    assert (torch.equal(x,y) if torch.is_tensor(x) else x==y),(u,i,key)
   assert torch.isfinite(cached['vae_latent']).all()
   assert raw['action_mask'].sum()==20*min(m-i,32) and raw['proprio_mask'].sum()==20
   assert raw['video_mask'].tolist()==[i+j<=m for j in range(0,33,4)]
   assert len(raw['video'])==9 and raw['video'][0].size==(320,384)
   dec=r.denormalize_action(raw['action'])
   np.testing.assert_allclose(dec[:min(m-i,32)],true[i+1:i+33],atol=2e-5)
   counts['native_cached_pairs']+=1
   batch.setdefault(row['quality'],cached)
   if any(row[a+'_segments']==2 for a in arms):batch.setdefault('pair',cached)
 opts=yaml.safe_load((D/'settings.yaml').read_text())
 sampler=WindowSampler(ds,opts['sampling'],0,16,128,350)
 order=list(sampler)
 samples=list(batch.values())+[ds[i] for i in order[:4]]
 b=collate([{k:s[k] for k in (*STATIC,'future_gpm_target','future_gpm_valid')} for s in samples])
 layout=Layout.from_present(b['entity_present'])
 assert tuple(layout.pack(b['future_gpm_valid']).shape[1:])==(44,2,24,20)
 with torch.no_grad():
  y=MotionEncoder().eval()({k:b[k] for k in STATIC},layout);assert y.isfinite().all()
 counts['motion_batch']=len(samples)
 counts['tasks']=len(representative)
 counts.update(ds.table['quality'].to_pylist())
 print('native',counts,flush=True)
 vae=pre.load_vae()
 err=[]
 for ep,tab in representative[::10]:
  u=ep['episode_uid'];m=len(tab)
  # Reproduce B4 order, including the final repeat. The bf16 kernel may vary by lane.
  keys=[0,m//3,m//2,m-1]
  blocks=sorted({(i//pre.BATCH)*pre.BATCH for i in keys})
  starts=[i+j for i in blocks for j in range(pre.BATCH) if i+j<m]
  assert len(set(starts))==len(starts) and starts[-1]==m-1
  buf=pixels(Path(ep['episode_path']))
  r,lookup=reader(ep['task_name'])
  for i in keys:
   original=r._build_sample(lookup['episode0'],i)
   assert np.array_equal(np.stack(original['video']),buf[np.minimum(i+np.arange(0,33,4),m)])
  actual=pre.encode(vae,torch.from_numpy(buf),starts)
  stored=torch.stack([latent(u,i) for i in starts])
  diff=(actual.float()-stored.float()).abs()
  err.append(dict(uid=u,starts=starts,max=float(diff.max()),mean=float(diff.mean())))
  assert torch.equal(actual,stored),err
  counts['vae_reencoded']+=len(set(starts))
 save(D/'reports/verify.json',dict(checks=counts,vae=err,sampling=sampler.stats))
 print('complete',counts)
if __name__=='__main__':main()
