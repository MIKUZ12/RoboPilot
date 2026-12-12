from motion import *
from tracking import Segmenter,candidates,track
import argparse,sys,subprocess,traceback,shutil,concurrent.futures as futures,multiprocessing as mp
def pilot(rows):
 seen=set();chosen=[]
 for r in rows:
  if r['task_name'] not in seen:
   chosen.append(r);seen.add(r['task_name'])
 return chosen
def extract(r,seg,stage):
 with h5py.File(r['episode_path'],'r') as h:
  z=geometry(h);np.savez(stage/'eef_tracks.npz',**z)
  rgb=[decode(x) for x in h['vision/cam_head/colors'][:]]
 gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
 j=load(r['annotation_path']) if r['annotation_status']=='ok' else {}
 cs=candidates(j) if j else []
 seg.run(rgb,cs)
 (stage/'object_masks').mkdir(exist_ok=True)
 tracks={}
 for c in cs:
  tr=track(c,gray,stage)
  for k,v in tr.items():tracks[c['effect']+'_'+k]=v
  c['key'].clear()
 np.savez_compressed(stage/'object_tracks.npz',**tracks)
 save(stage/'tracks.json',dict(version=rules['version'],sam='facebook/sam2.1-hiera-tiny',rules=rules,episode_uid=r['episode_uid']))
def annotate(r,stage,rev):
 uid=r['episode_uid'];n=r['episode_length'];z=dict(np.load(stage/'eef_tracks.npz'))
 j=load(r['annotation_path']) if r['annotation_status']=='ok' else {}
 cs=candidates(j) if j else []
 with np.load(stage/'object_tracks.npz') as f:tracks=dict(f)
 associations=[];plans={};schedule={a:[] for a in arms};refs={};mapping={};intervals=[];pending=[]
 for c in cs:
  ef=c['effect'];tr={k[len(ef)+1:]:v for k,v in tracks.items() if k.startswith(ef+'_')}
  assoc,result=evidence(c,tr,z);associations.append(assoc)
  l=c['l'];oid=c['oid'];valid=tr['mask_validity']
  backfilled=any(ed['object_id']==oid and ed['start']<=l<ed['reference_frame'] for repair in j.get('temporal_bbox_repairs',[]) for ed in repair.get('edits',[]))
  ref=bool(valid[0]) and not backfilled
  if backfilled:assoc['reasons'].append('future_bbox_repair')
  refs[ef]=dict(object_id=oid,reference_frame=l if ref else None,reference_mask='object_masks/'+ef+'.npz' if ref else None,index=0 if ref else None,source='SAM2.1-tiny',instance_scope='explicit' if 'object_id' in c['subs'][0] else 'candidate_only')
  if not valid[0]:assoc['reasons'].append('no_mask_at_issue')
  if not result:continue
  if r['task_name']!='push_T' and any(not assoc['arms'][a]['closed'] for a in result[0]):assoc['reasons'].append('no_closed_grasp_evidence')
  parts,p,ok=result
  a,b=assoc['start'],assoc['end']
  if r['task_name'] in ('fold_clothes','fasten_screws','pour_liquid_into_cup','pour_balls_into_vase','play_Xylophone','press_by_number','deposit_coin'):
   assoc['reasons'].append('deformation_rotation_tool_or_handoff_ambiguous')
  if assoc['reasons']:continue
  obj=(p[a-l:b-l+1]+.5)*[320/r['camera_shape'][1],256/r['camera_shape'][0]]-.5
  for arm in parts:
   rec=assoc['arms'][arm];start=rec['start'];end=rec['end']
   pending.append(dict(arm=arm,assoc=assoc,c=c,rec=rec,issue=l,start=start,end=end,obj=obj,ok=ok[a-l:b-l+1]))
 for arm in arms:
  seq=sorted([x for x in pending if x['arm']==arm],key=lambda x:x['start'])
  tcp=z[arm+'_canvas'];proj=z[arm+'_projection_valid'];v=norm(velocity(tcp))
  prev=-1
  for k,x in enumerate(seq):
   assoc=x['assoc'];c=x['c'];ef=c['effect'];rec=x['rec']
   start,end=x['start'],x['end'];issue=max(prev+1,x['issue'])
   if issue>start:
    assoc['reasons'].append('overlap_'+arm);continue
   # Split connector at a low-speed point before the next approach.
   stop=min(n-1,end+rules['max_post_frames'])
   # Contact can precede the demonstrator's first visible retreat by a few frames.
   release=end
   if rec['closed']:
    while release<n-1 and release<end+5 and z[arm+'_gripper'][release]<.86:release+=1
   if k+1<len(seq):
    following=seq[k+1];ns=following['start']
    stop=min(stop,(end+ns)//2,ns-1)
   for i in range(release+1,stop+1):
    if v[i:i+4].max(initial=0)<.35 or abs(z[arm+'_gripper'][i]-z[arm+'_gripper'][i-1])>.25 and z[arm+'_gripper'][i]<.5:
     stop=i-1;break
   stop=max(stop,end)
   if not proj[issue:stop+1].all():assoc['reasons'].append('invalid_post_projection');continue
   pid=arm+'_'+ef
   plan=dict(plan_id=pid,arm=arm,object_ref=c['oid'],effect_ref=ef)
   for key,points,origin,valid in [('pre',tcp[issue:start],issue,proj[issue:start]),('object',x['obj'],assoc['start'],x['ok']),('post',tcp[end+1:stop+1],end+1,proj[end+1:stop+1])]:
    pts,pm=path(points,origin,valid)
    plan[key+'_path']=pts
    if pm:
     for name,val in pm.items():mapping[pid+'_'+key+'_'+name]=val
   plan['phase_present']=[bool(plan[key+'_path']) for key in ('pre','object','post')]
   plans[pid]=plan
   complete=stop
   for i in range(stop+1,n):
    if v[i]>.75 or abs(z[arm+'_gripper'][i]-z[arm+'_gripper'][i-1])>.08:break
    complete=i
   entry=dict(plan_id=pid,arm=arm,effect_id=ef,object_id=c['oid'],issue=issue,start=start,end=end,post_end=stop,until=complete,boundary_uncertain=rec['uncertain'] or assoc['max_gap']>0,confidence=round(float(assoc['coverage']*rec['agreement']),5),holds=rec['holds'])
   schedule[arm].append(entry);prev=stop
  for x,y in zip(schedule[arm],schedule[arm][1:]):x['until']=min(x['until'],y['issue']-1)
  intervals+=schedule[arm]
 save(stage/'complete_plans.json',plans);save(stage/'plan_schedule.json',schedule)
 save(stage/'interaction_intervals.json',intervals);save(stage/'arm_object_associations.json',associations)
 save(stage/'object_references.json',refs);np.savez_compressed(stage/'progress_mapping.npz',**mapping)
 out=dict(episode_uid=uid,boundary_revision=4,version=rules['version'],code=rev,source=r['source_version'],annotation=r['annotation_version'],rules=rules,model='facebook/sam2.1-hiera-tiny',status='success' if plans and all(not a['reasons'] for a in associations) else 'degraded',plans=len(plans),effects=len(cs),object_valid=sum(int(v.sum()) for k,v in tracks.items() if k.endswith('_mask_validity')),object_frames=sum(len(v) for k,v in tracks.items() if k.endswith('_mask_validity')),projected=sum(int(z[a+'_projection_valid'].sum()) for a in arms))
 save(stage/'provenance.json',out);return out
def worker(args):
 gpu,rows,rev=args;seg=None;results=[]
 for r in rows:
  uid=r['episode_uid'];folder=A/uid;stage=S/(uid+'.partial')
  try:
   if (folder/'provenance.json').exists():
    prior=load(folder/'provenance.json')
    if prior.get('boundary_revision')==4 and prior['rules']==rules and prior['source']==r['source_version'] and prior['annotation']==r['annotation_version']:
     results.append(prior);continue
    stage.mkdir(exist_ok=True)
   stage.mkdir(exist_ok=True)
   if (folder/'tracks.json').exists() and load(folder/'tracks.json')['rules']==rules:
    for f in ['eef_tracks.npz','object_tracks.npz','tracks.json','object_masks']:
     if not (stage/f).exists():
      if (folder/f).is_dir():shutil.copytree(folder/f,stage/f,copy_function=os.link)
      else:os.link(folder/f,stage/f)
   if not (stage/'tracks.json').exists() or load(stage/'tracks.json')['rules']!=rules:
    if seg is None:seg=Segmenter('cuda:'+str(gpu))
    extract(r,seg,stage)
   out=annotate(r,stage,rev)
   old=S/(uid+'.previous.'+str(os.getpid()))
   if folder.exists():folder.rename(old)
   stage.rename(folder)
   if old.exists():shutil.rmtree(old)
  except Exception:
   out=dict(episode_uid=uid,status='failed',error=traceback.format_exc())
   print(out,flush=True)
   if 'CUDA' in out['error'] or 'from_pretrained' in out['error']:raise
  save(S/(uid+'.json'),out);results.append(out)
 return results
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('mode',choices=['pilot','full']);parser.add_argument('--uid');parser.add_argument('--workers',type=int,default=8)
 args=parser.parse_args()
 train=set(load(M/'split_manifest.json')['train']);rows=[r for r in episodes() if r['episode_uid'] in train]
 if args.mode=='pilot':rows=pilot(rows)
 else:assert load(R/'pilot_gate_report.json')['passed']
 if args.uid:rows=[r for r in rows if r['episode_uid']==args.uid]
 assert rows
 rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
 print(args.mode,len(rows),flush=True)
 with futures.ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
  result=sum(pool.map(worker,[(i%8,rows[i::args.workers],rev) for i in range(args.workers)]),[])
 save(S/(args.mode+('.retry' if args.uid else '')+'.json'),result)
 errors=[e for e in result if e['status']=='failed']
 print('Episodes',len(result),'plans',sum(e.get('plans',0) for e in result),'errors',len(errors),flush=True)
 if errors:sys.exit(1)
