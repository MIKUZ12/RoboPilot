"""Write only changed sidecars, plus a complete opt-in native window manifest."""
from grasp import *
from intent import classify
import pandas as pd
DEST=P/'manifests'
def convert(ep):
 uid=ep['episode_uid'];n=ep['episode_length'];task=ep['task_name']
 changes,logs=recover(ep)
 if not changes:return None,logs
 base=sequence(uid);masks=mask_index(uid,n,base)
 old=delta(uid);patch={};omit=set();raw=record(uid)
 for idx,(group,x,ok,hits,assoc,log) in changes.items():
  s=base[idx-1];ef=assoc['effect_id'];a,b=log['a'],log['b'];arm=s['arm']
  omit.update(v['id'] for v in group[1:])
  assert not any(v['next_id'] in omit for v in base)
  sid='attachment_'+str(idx);key=sid+'_curve_'
  s.update(kind='OBJECT',role='object',source=log['proxy'],reference=ef,ref_start=a,
           uncertain=True,confidence=min(.8,s['confidence']),sid=sid,hi=b)
  patch[key+'start']=np.int32(a);patch[key+'dense']=x;patch[key+'valid']=ok
  # The only added mask supervision is measured foreground of this same instance.
  masks.setdefault(ef,np.zeros(n,bool))
  for i,hit in enumerate(hits):
   masks[ef][a+i]=hit is not None
   patch[ef+'_fg_'+str(a+i)]=np.stack(hit[1:]).astype(np.uint16) if hit is not None else np.empty((2,0),np.uint16)
  assert hits[0] is not None
 seq=[s for s in base if s['id'] not in omit]
 remap={s['id']:i for i,s in enumerate(seq,1)}
 for s in seq:
  s['id']=remap[s['id']]
  if s['next_id']:s['next_id']=remap[s['next_id']]
 with np.load(V/'annotations'/uid/'progress.npz') as pm:
  w,m=classify(uid,task,n,raw,seq,ChainMap(patch,old,pm),masks,None,curve)
 for idx,(_,_,_,_,_,log) in changes.items():
  log['plan_id']=remap[idx]
  log['effective']=int(np.sum(w[log['arm']+'_plan_id'].to_numpy()==remap[idx]))
 tmp=OUT/(uid+'.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**patch)
 tmp.replace(OUT/(uid+'.npz'))
 save(OUT/(uid+'.json'),dict(segments=seq,grasp_events=logs))
 return (uid,w,m,[dict(episode_uid=uid,task_name=task,**s) for s in seq]),logs

def run_task(name):
 tasks=episodes([name]);logs=[];updated={}
 for ep in tasks:
  result,info=convert(ep);logs.extend(info)
  if result:updated[result[0]]=result
 d=P/'state'/name;d.mkdir(parents=True,exist_ok=True)
 for i,key in enumerate(['windows','sampling_metadata','segments'],1):
  old=pq.read_table(O/'state'/name/(key+'.parquet'))
  uids=old['episode_uid'].to_numpy()
  bounds=np.r_[0,np.flatnonzero(uids[1:]!=uids[:-1])+1,len(uids)]
  items=[]
  for l,h in zip(bounds[:-1],bounds[1:]):
   uid=uids[l];changed=uid in updated
   t=old.slice(int(l),int(h-l))
   if changed:
    new=updated[uid][i]
    if i==3:t=pa.Table.from_pylist(new,schema=old.schema)
    else:
     assert new['t'].equals(t['t']) and new['episode_uid'].equals(t['episode_uid'])
     t=new
   if i==1:t=t.append_column('physical',pa.array(np.full(len(t),changed)))
   items.append(t)
  write(d,key,pa.concat_tables(items).combine_chunks())
 save(d/'status.json',logs)
 print(name,len(updated),sum(x['status']=='accepted' for x in logs),flush=True)
def combine():
 for key in ('windows','sampling_metadata','segments'):
  tabs=[]
  for task in jobs():
   if task in TASKS:t=pq.read_table(P/'state'/task/(key+'.parquet'))
   else:
    t=pq.read_table(O/'state'/task/(key+'.parquet'))
    if key=='windows':t=t.append_column('physical',pa.array(np.zeros(len(t),bool)))
   tabs.append(t.select(tabs[0].column_names) if tabs else t)
  t=pa.concat_tables(tabs)
  if key!='segments':
   ref=pq.read_table(M/'windows.parquet',columns=['episode_uid','t'])
   assert all(t[c].equals(ref[c]) for c in ref.column_names)
  write(DEST,key,t)
 for name in ('episodes.parquet','split_manifest.json','robodojo_normalization_stats.npy'):
  if not (DEST/name).exists():(DEST/name).symlink_to('../../manifests/'+name)
 events=pd.DataFrame([s for task in TASKS for s in load(P/'state'/task/'status.json')])
 events.to_csv(P/'reports/grasp_events.csv',index=False)
if __name__=='__main__':
 for d in [DEST,OUT,P/'reports/visualizations',P/'state']:d.mkdir(exist_ok=True,parents=True)
 if '--pilot' in sys.argv:
  for ep in episodes(TASKS[:2]):
   if ep['episode_uid'].endswith('0000000'):
    r,info=convert(ep);print([(s['a'],s['proxy'],s['effective']) for s in info if s['status']=='accepted'])
    write(P/'state',ep['task_name'],r[1].append_column('physical',pa.array(np.ones(len(r[1]),bool))))
 else:
  with ProcessPoolExecutor(2) as pool:list(pool.map(run_task,[t for t in TASKS if t in sys.argv or not (P/'state'/t/'status.json').exists()]))
  combine()
