from common import *
import h5py,collections,re
from concurrent.futures import ProcessPoolExecutor
def fields(x,k='',out=None):
 if out is None:out=set()
 if isinstance(x,dict):
  for key,v in x.items():fields(v,k+'.'+key if k else key,out)
 elif isinstance(x,list):
  for v in x:fields(v,k+'[]',out)
 else:out.add(k+':'+type(x).__name__)
 return out
def cached(p):
 f=S/'audit'/(p.parents[2].name+'__'+p.stem+'.json')
 if f.exists():
  r,sch,k=load(f);return r,sch,set(k)
 r,sch,k=scan(p)
 if not r['failure_reason']:save(f,[r,sch,sorted(k)])
 return r,sch,k
def scan(p):
 task=p.parents[2].name
 ap=J/task/'arx_x5/annotations'/(p.stem+'.json')
 u=task+'__'+p.stem
 r=dict(episode_uid=u,task_name=task,episode_path=str(p),annotation_path=str(ap),episode_length=0,camera_shape=[],source_version='',annotation_version='',alignment_status='failed',available_fields=[],camera_calibration_available=False,object_state_available=False,contact_state_available=False,annotation_status='missing',failure_reason='',head_change=None,sync_shift=None,valid_boxes=0,place_boxes=0,objects=0,candidates=0,overlap=False,annotation_format='',bad_boxes=0,active_index_outside=0,inclusive_evidence=0,decoded=0,instruction='',object_ids=[],frequency=0)
 schema={}; keys=set()
 try:
  with h5py.File(p,'r') as h:
   def visit(k,v):
    if isinstance(v,h5py.Dataset):schema[k]=[list(v.shape),str(v.dtype)]
   h.visititems(visit)
   r['available_fields']=list(schema)
   r['object_state_available']=any(re.search('object|instance|segmentation|mask|depth|simulator',k,re.I) for k in schema)
   r['contact_state_available']=any('contact' in k for k in schema)
   n=len(h['state/left_ee_poses'])
   r.update(episode_length=n,source_version=h['data_format_version'][()].decode(),instruction=h['instruction'][()].decode(),frequency=int(h['additional_info/frequency'][()]),sync_shift=int(h.attrs.get('robodojo38_state_shift',0)))
   assert n>1 and r['instruction'].strip() and r['sync_shift']==1,'sync/instruction'
   shifted=set(json.loads(h.attrs['robodojo38_shifted_keys']))
   for k in schema:
    if k.startswith(('state/','action/')) or k.endswith('extrinsic_matrix'):
     assert k in shifted and len(h[k])==n and np.array_equal(h[k][0],h[k][1]),k+' shift'
   for a in arms:
    x=h[f'state/{a}_ee_poses'][:];g=h[f'state/{a}_ee_joint_states'][:]
    assert x.shape==(n,7) and np.isfinite(x).all() and abs(np.linalg.norm(x[:,3:],axis=1)-1).max()<=1e-6,'pose'
    assert g.shape==(n,1) and g.min()>=-1e-8 and g.max()<=1+1e-8,'gripper'
   for c in ['cam_head','cam_left_wrist','cam_right_wrist']:
    cam=h['vision/'+c];v=cam['colors'];shape=cam['shape'][:].tolist()
    assert len(v)==n,c+' length'
    for key in ['extrinsic_matrix','intrinsic_matrix']:
     q=cam[key][:]
     assert np.isfinite(q).all() and np.all(abs(np.linalg.det(q))>1e-9),key
    if c=='cam_head':
     e=cam['extrinsic_matrix'][:];r.update(camera_shape=shape,head_change=float(abs(e-e[0]).max()))
    for i in range(0,n,64):
     for b in v[i:i+64]:
      assert list(decode(b).shape)==shape,c+' JPEG'
      r['decoded']+=1
   r.update(camera_calibration_available=True,alignment_status='ok')
  if not ap.exists():raise ValueError('missing annotation')
  r['annotation_status']='invalid'
  j=load(ap);keys=fields(j)
  height,width=r['camera_shape'][:2]
  r.update(annotation_version=str(j['schema_version']),annotation_format=j['annotation_format'],candidates=len(j['subtasks']),objects=len(j.get('objects',[])))
  assert j['frame_count']==n and j['image_shape']==[height,width] and j['camera_name']=='cam_head' and j['bbox_format']=='xyxy_exclusive','annotation geometry'
  assert j['frequency']==r['frequency'] and j['instruction'].strip()==r['instruction'].strip(),'instruction/frequency mismatch'
  def boxes(o,k,v):
   b=np.array(o[k]);m=np.array(o[v],bool)
   assert b.shape==(n,4) and m.shape==(n,),k
   x,y,X,Y=b.T;valid=(x>=0)&(y>=0)&(X<=width)&(Y<=height)&(X>x)&(Y>y)
   r['bad_boxes']+=int((m&~valid).sum())
   return int((valid&m).sum())
  r['valid_boxes']=boxes(j,'active_object_bbox','bbox_valid')
  if 'place_target_bbox' in j:r['place_boxes']=boxes(j,'place_target_bbox','place_target_bbox_valid')
  obs=j.get('objects',[]);ids=[o['object_id'] for o in obs];r['object_ids']=ids
  assert len(set(ids))==len(ids),'duplicate ID'
  for o in obs:boxes(o,'resolved_bbox','resolved_bbox_valid')
  idx=np.array(j['active_subtask_index']);assert len(idx)==n,'index length'
  cover=np.zeros(n,int);ok=idx==-1
  for s in j['subtasks']:
   l,b=s['start_frame'],s['end_frame'];assert 0<=l<=b<n,'bounds'
   if 'object_id' in s and ids:assert s['object_id'] in ids,'unknown id'
   cover[l:b+1]+=1;ok[l:b+1]|=idx[l:b+1]==s['index']
   r['inclusive_evidence']+=int(idx[b]==s['index'])
  r.update(active_index_outside=int((~ok).sum()),overlap=bool(cover.max()>1),annotation_status='ok')
 except Exception as e:r['failure_reason']=repr(e)
 return r,schema,keys
if __name__=='__main__':
 ps=sorted(p for p in H.glob('*/arx_x5/data/episode_*.hdf5') if not re.search('test|eval|validation',p.parents[2].name,re.I))
 assert ps
 (S/'audit').mkdir(exist_ok=True)
 print('Auditing',len(ps),ps[0],flush=True)
 with ProcessPoolExecutor(int(os.getenv('WORKERS',48))) as pool:results=list(pool.map(cached,ps))
 rows=[r for r,_,_ in results];writepq(M/'episodes.parquet',rows)
 tasks=sorted(set(r['task_name'] for r in rows))
 save(R/'dataset_schema.json',dict(hdf5={r['episode_uid']:v for r,v,_ in results},json=sorted(set.union(*(k for _,_,k in results)))))
 unmatched=set(map(str,J.glob('*/arx_x5/annotations/episode_*.json')))-{r['annotation_path'] for r in rows}
 train=[r['episode_uid'] for r in rows if r['alignment_status']=='ok']
 save(M/'split_manifest.json',dict(train=train,val=[],selection='Steer-S1 synchronized demonstration tree only. No eval roots. Native split selects all episodes.'))
 save(M/'source_manifest.json',dict(hdf5=H,annotations=J,orphan_annotations=sorted(unmatched),release='Steer-S1',tasks=tasks,episodes=len(ps),key='task__episode',index='episodes.parquet'))
 def stats(rs):
  return {**{k:sum(r[k] for r in rs) for k in ['episode_length','decoded','valid_boxes','place_boxes','objects','candidates','overlap','bad_boxes','active_index_outside','inclusive_evidence']},'episodes':len(rs),'max_head_change':max((r['head_change'] or 0 for r in rs),default=0),**{k:dict(collections.Counter(r[k] for r in rs)) for k in ['alignment_status','annotation_status','annotation_format','source_version','annotation_version','sync_shift','failure_reason']}}
 report=stats(rows)
 save(R/'alignment_report.json',dict(total=report,tasks=len(tasks),orphan_annotations=len(unmatched),failures={r['episode_uid']:r['failure_reason'] for r in rows if r['failure_reason']}))
 save(R/'source_annotation_coverage.json',{task:stats([r for r in rows if r['task_name']==task]) for task in tasks})
 print(report,flush=True)
