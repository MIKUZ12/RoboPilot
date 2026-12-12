from dataset import *
from windows import timelines
from process import pilot
from motion import simplify,path
from native import read_calibrated_eef20
from collections import Counter
import torch.nn.functional as F
from PIL import Image
evidence={};passed=[];details={}
def check(name,condition):
 if not condition:raise ValueError(name)
def run():
 rows=pilot(episodes());data=CollaborativeDataset(pilot=True)
 table=pq.read_table(S/'pilot_windows.parquet').to_pandas()
 counts=Counter(table.bucket)
 check('one per task',len(rows)==len(load(M/'source_manifest.json')['tasks']))
 check('demo membership',set(table.episode_uid)<=set(load(M/'split_manifest.json')['train']))
 check('population',len(data)==sum(r['episode_length']-1 for r in rows))
 check('no orphan',not load(M/'source_manifest.json')['orphan_annotations'])
 total=Counter();offsets=[];has_vis=0
 for r in rows:
  uid=r['episode_uid'];task=r['task_name'];n=r['episode_length'];sc=side(uid);q=sc.dir
  check('alignment',r['alignment_status']=='ok' and r['annotation_status']=='ok' and r['sync_shift']==1 and r['decoded']==n*3 and not r['bad_boxes'] and r['head_change']<=rules['head_delta'])
  ds,lookup=task_reader(task);index=lookup[uid.split('__')[-1]]
  check('reader ordering',Path(ds._episode_files[index]).resolve()==Path(r['episode_path']))
  s=ds._build_sample(index,0);raw=read_calibrated_eef20(r['episode_path'],ds.calibration,0,33)
  check('80D',s['action'].shape==(32,80) and s['proprio'].shape==(1,80))
  check('achieved future EEF',np.allclose(ds.denormalize_action(s['action'].numpy()),raw[1:],atol=2e-5))
  check('current state',np.allclose(ds.denormalize_action(s['proprio'].numpy()),raw[:1],atol=2e-5))
  check('canvas',len(s['video'])==9 and all(x.size==(320,384) for x in s['video']))
  with h5py.File(r['episode_path'],'r') as f:
   for k in [0,4,8]:
    rgb=decode(f['vision/cam_head/colors'][4*k])
    ref=np.asarray(Image.fromarray(rgb).resize((320,256),Image.Resampling.BILINEAR))
    check('native colors and time',np.array_equal(ref,np.asarray(s['video'][k])[:256]))
  tail=ds._build_sample(index,n-2)
  check('padding',tail['action_mask'].sum()==20 and tail['video_mask'].sum()==1)
  d=timelines(sc);refs=sc.refs
  for arm in arms:
   prev=-1
   for x in sc.schedule[arm]:
    pid=x['plan_id'];ef=x['effect_id'];pl=sc.plans[pid];t=x['issue']
    check('order',prev<t<=x['start']<=x['end']<=x['post_end']<=x['until']<n);prev=x['until']
    check('reference',refs[ef]['reference_frame']<=t and sc.mask(ef,refs[ef]['reference_frame']).sum()>=rules['min_mask_area'])
    check('static whitelist',set(pl)=={'arm','plan_id','object_ref','effect_ref','pre_path','object_path','post_path','phase_present'})
    ids=[pid if a==arm else None for a in arms]
    check('same published plan',sc.active(arm,t)==sc.active(arm,x['end'])==pid)
    g,v=sc.gpm(ids,x['post_end']+1);i=4*arms.index(arm)
    if x['post_end']+1<n and len([a for a in sc.entries.values() if a['effect_id']==ef])==1:
     check('cleared after post',not g[i:i+3].any() and v[i:i+3,:32].all())
    for key in keys:
     if not pl[key+'_path']:continue
     prefix=pid+'_'+key+'_';pm=sc.pm;dense=pm[prefix+'dense'];idx=pm[prefix+'indices']
     check('ordered geometry',idx[0]==0 and idx[-1]==len(dense)-1 and np.all(np.diff(idx)>0) and np.allclose(dense[idx],pl[key+'_path'],atol=1e-4) and np.all(np.diff(pm[prefix+'arc'])>=0))
     pts,known,_=suffix(pl,pm,key,int(pm[prefix+'start'])-1)
     check('future intact',known and np.allclose(pts,pl[key+'_path']))
     for hole in np.where(~pm[prefix+'valid'])[0][:1]:
      check('unknown not completed',not suffix(pl,pm,key,int(pm[prefix+'start'])+hole)[1]);total['unknown']+=1
    for a,b in x['holds']:
     check('hold',all(phase(x,i)=='Interaction' for i in range(a,b+1)));total['holds']+=1
    total['plans']+=1
  for a in load(q/'arm_object_associations.json'):
   ef=a['effect_id'];both=[e for e in sc.entries.values() if e['effect_id']==ef]
   if len(both)==2:
    l,b=sorted(both,key=lambda x:x['arm']);check('effect',l['arm']!=b['arm'] and a['participants']=='Both')
    check('shared arc',np.array_equal(sc.pm[l['plan_id']+'_object_progress'],sc.pm[b['plan_id']+'_object_progress']))
    g,v=sc.gpm([l['plan_id'],b['plan_id']],max(l['start'],b['start']))
    check('shared render',np.array_equal(g[1],g[5]));total['shared']+=1
   if a['participants']!='Unknown':
    for arm,rec in a['arms'].items():
     if 'start' in rec:check('evidence',rec['co_motion']>=rules['min_joint_frames'] and (rec['closed'] or rec['source_hint']))
  with np.load(q/'object_tracks.npz') as tr:
   for ef,ref in refs.items():
    ok=tr[ef+'_mask_validity'];points=tr[ef+'_point_visibility'];rep=tr[ef+'_representative_track']
    check('occlusion',np.all(~np.isfinite(rep[~ok])) and np.all(points[ok].sum(1)>=rules['min_points']))
    total['masked_frames']+=int(ok.sum());total['unknown_frames']+=int((~ok).sum())
  dd=R/'pilot_visualizations'/uid
  has_vis+=int(all((dd/p).exists() for p in ['head.mp4','eef.mp4','objects.mp4','timeline.png','review.jpg']))
  details[uid]=dict(plans=len(sc.plans),effects=len(refs),native_tail_actions=1)
 evidence.update(native_episodes=len(rows),visualizations=has_vis,**total);passed.append('A')
 check('overlay files',has_vis==len(rows))
 review=load(R/'pilot_visualizations'/'review.json')
 check('visual audit recorded',review['checked'] and review['examples'])
 check('track validity',total['masked_frames'] and total['unknown_frames'])
 passed.append('B')
 check('dual timelines',total['shared'] and total['holds'] and any((table.left_phase!=table.right_phase)&table.left_plan_id.notna()&table.right_plan_id.notna()))
 check('foldback',simplify(np.array([[0.,0.],[10,0],[0,0]])).tolist()==[0,1,2])
 passed.append('C')
 from verify_progress import check as verify_progress
 verify_progress()
 curve=np.array([[12.,12.],[44,12],[44,12],[44,12],[12,12]])
 check('paused arc',np.diff(np.linalg.norm(np.diff(curve,axis=0),axis=1)[1:3]).item()==0)
 check('subpixel',not np.allclose(line([[5,5]]),line([[5.6,5]])))
 check('high grid localization',np.argmax(line([[9,9]]))!=np.argmax(line([[1,1]])))
 check('all buckets',set(counts)=={'Base-replay','Guided-core','Guided-transition'})
 ids=table.groupby('bucket').head(2).index.tolist()
 cross=table[(table.joint_new_intent_ratio>0)&(table.bucket=='Guided-transition')&(table.real_actions==32)]
 check('crossing',len(cross)>0);ids+=cross.head(4).index.tolist()
 for idx in ids:
  sample=data[idx];row=table.iloc[idx];uid=row.episode_uid;ds,lookup=task_reader(row.task_name)
  native=ds._build_sample(lookup[uid.split('__')[-1]],int(row.t))
  for k in ('action','action_mask','proprio','proprio_mask','video_mask'):check('native '+k,torch.equal(sample[k],native[k]))
  check('no metadata',set(sample)==set(NATIVE+['complete_plan','phase_present','plan_present','reference_entities','future_gpm_target','future_gpm_valid']))
  g=sample['future_gpm_target'];v=sample['future_gpm_valid']
  check('shape',g.shape==(2,8,48,40) and not g[:,:,32:].any() and not v[:,:,32:].any())
  u=F.pixel_unshuffle(g,2);check('fold',u.shape==(2,32,24,20) and torch.equal(F.pixel_shuffle(u,2),g))
  if row.bucket=='Base-replay':
   check('base',not v.any() and not sample['plan_present'].any() and sample['prompt']==native['prompt'])
  else:
   sc=side(uid);issued=[sc.active(a,row.t) for a in arms]
   check('input keyed',np.array_equal(g[1].numpy(),sc.gpm(issued,row.t+32)[0]))
   if row.joint_new_intent_ratio>0:check('continuous target',sample['action_mask'].sum()==640)
 passed.extend(['D','E']);evidence.update(windows=len(table),buckets=dict(counts),crossing_checked=len(cross.head(4)),visual_review=review)
if __name__=='__main__':
 import traceback
 err=None
 try:run()
 except Exception:
  err=traceback.format_exc();print(err)
 report=dict(passed=err is None,gates=passed,evidence=evidence,episodes=details,error=err,rules=rules)
 save(R/'pilot_gate_report.json',report)
 (R/'pilot_gate_report.md').write_text('# 代表样本验证\n\n'+str(passed)+'\n\n```json\n'+json.dumps(evidence,ensure_ascii=False,indent=2)+'\n```\n'+(err or '视觉抽查范围见 review.json。共运动和夹爪为接触代理，不能视为物理接触真值。'))
 print(passed,evidence)
 if err:raise SystemExit(1)
