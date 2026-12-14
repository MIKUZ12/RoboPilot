from dynamic import *
from clean_objects import sequence,delta
from collections import ChainMap
import pyarrow as pa,pyarrow.parquet as pq
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
M=O/'manifests'
def save(path,value):
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def curve(pm,s):
 k=s['sid']+'_curve_';i=s['lo']-int(pm[k+'start']);j=i+s['hi']-s['lo']+1
 assert i>=0 and j<=len(pm[k+'dense'])
 return pm[k+'dense'][i:j],pm[k+'valid'][i:j].astype(bool)
def episode(ep):
 uid,task,n=[ep[k] for k in ['episode_uid','task_name','episode_length']]
 data=record(uid)
 if (O/'annotations'/(uid+'.json')).exists():
  seq=sequence(uid)
 elif task=='fold_clothes':
  seq=[s for a in arms for s in fold(a,data[a])]
 else:
  from general import segments,conveyor
  seq=conveyor(uid,data) if task=='match_and_pick_from_conveyor' else segments(uid,data)
 for idx,s in enumerate(seq,1):
  s['id']=idx
  for k,v in dict(sid='',pid='',reference='',next_id=0,ref_start=-1).items():s.setdefault(k,v)
 with np.load(V/'annotations'/uid/'progress.npz') as pm:
  w,m=windows(uid,task,n,data,seq,ChainMap(delta(uid),pm),ep.get('annotation_path'))
 if not (O/'annotations'/(uid+'.json')).exists():save(O/'annotations'/(uid+'.json'),seq)
 return w,m,[dict(episode_uid=uid,task_name=task,**s) for s in seq]
def mask_index(uid,n,seq):
 result={}
 if not any(s['reference'] for s in seq):return result
 refs=load(A/uid/'object_references.json')
 local=delta(uid)
 for s in seq:
  ef=s['reference']
  if not ef or ef in result:continue
  if ef+'_seen' in local:
   arr=np.zeros(n,bool);lo=int(local[ef+'_base']);v=local[ef+'_seen'];arr[lo:lo+len(v)]=v;result[ef]=arr
   continue
  r=refs[ef];lo=r['reference_frame']
  with np.load(A/uid/r['reference_mask']) as z:
   valid=np.diff(z['offsets'])>0
  arr=np.zeros(n,bool);arr[lo:lo+len(valid)]=valid[:n-lo]
  if s['source']=='repair':
   with np.load(R/'robopilot_v3_4_data'/'repairs'/uid/(ef+'.npz')) as z:
    for k in z.files:
     if k.startswith('frame_'):arr[int(k[6:])]=True
  result[ef]=arr
 return result
def windows(uid,task,n,data,seq,pm,annotation_path):
 belt=load(annotation_path) if task=='match_and_pick_from_conveyor' else None
 masks=mask_index(uid,n,seq)
 from intent import classify
 return classify(uid,task,n,data,seq,pm,masks,belt,curve)
def write(d,name,table):
 p=d/(name+'.parquet');tmp=p.with_suffix('.tmp');pq.write_table(table,tmp,compression='zstd');tmp.replace(p)
def build(arg):
 task,eps=arg;d=O/'state'/task;d.mkdir(exist_ok=True)
 done=d/'windows.parquet';done.unlink(missing_ok=True)
 w,m,s=zip(*(episode(e) for e in eps))
 win=pa.concat_tables(w).combine_chunks()
 write(d,'segments',pa.Table.from_pylist([i for x in s for i in x]))
 write(d,'sampling_metadata',pa.concat_tables(m).combine_chunks())
 write(d,'windows',win)
 print(task,dict(Counter(win['quality'].to_pylist())),flush=True)
def jobs():
 result={}
 for e in pq.read_table(V/'manifests/episodes.parquet',columns=['episode_uid','task_name','episode_length','annotation_path']).to_pylist():
  result.setdefault(e['task_name'],[]).append(e)
 return result
def merge(tasks):
 for k in ['windows','sampling_metadata','segments']:
  tables=[pq.read_table(O/'state'/t/(k+'.parquet')) for t in tasks]
  table=pa.concat_tables([x.select(tables[0].column_names) for x in tables])
  if k!='segments':
   old=pq.read_table(V/'manifests/windows.parquet',columns=['episode_uid','t'])
   assert all(table[col].equals(old[col]) for col in old.column_names)
  write(M,k,table)
 for name in ('episodes.parquet','split_manifest.json','robodojo_normalization_stats.npy'):
  if not (M/name).exists():(M/name).symlink_to('../../'+V.name+'/manifests/'+name)
if __name__=='__main__':
 tasks=jobs()
 if '--all' in sys.argv:
  with ProcessPoolExecutor(2) as pool:
   list(pool.map(build,[(k,v) for k,v in tasks.items() if k in sys.argv[1:] or not (O/'state'/k/'windows.parquet').exists() or 'left_issue' not in pq.read_schema(O/'state'/k/'windows.parquet').names]))
  merge(tasks)
 else:
  for k in sys.argv[1:]:build((k,tasks[k]))
