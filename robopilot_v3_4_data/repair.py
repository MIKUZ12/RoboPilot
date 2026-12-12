"""On-demand SAM with reference appearance and two-sided FB-LK checks."""
from shared import *
from tracking import Segmenter,pick,flow
from motion import evidence
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from collections import Counter
P=cfg['repair']
def histogram_pixels(im,m):
 px=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)[m>0].astype('f')
 if not len(px):return px
 return px[np.linspace(0,len(px)-1,min(96,len(px)),dtype=int)]
def nearby(im,m,ref):
 px=histogram_pixels(im,m)
 if not len(px) or not len(ref):return 0
 return float((norm(px[:,None]-ref[None]).min(1)<P['max_color_distance']).mean())
def verify(r,c,assoc,z,tr,seg,cam):
 uid=r['episode_uid'];ef=c['effect'];l=c['l'];s=assoc['start'];b=assoc['end']
 status=dict(uid=uid,effect=ef,task=r['task_name'],requests=0,sam_ok=0,dual_ok=0,reason='')
 def fail(k):status['reason']=k;return status
 parts=[a for a in arms if 'start' in assoc['arms'].get(a,{})]
 if len(parts)!=1 or not all(assoc['arms'][a]['closed'] and assoc['arms'][a]['source_hint'] for a in parts):return fail('ambiguous_actor')
 arm=parts[0]
 original=tr['mask_validity'].astype(bool);ok=c['ok'];raw=tr['representative_track'].copy()
 if not original[0] or not ok[s] or not ok[b] or any(j-i+1>P['max_gap'] for i,j in runs(~ok[s:b+1])):return fail('source_or_reference_gap')
 miss=np.flatnonzero(~original[s-l:b-l+1]&ok[s:b+1])+s
 if not len(miss):return fail('no_missing_frame_to_reprompt')
 bounds=[]
 for i,j in runs(~original):
  if j+l<s or i+l>b:continue
  if not i or j+1>=len(original):return fail('no_bracketing_observation')
  bounds.append((l+i-1,l+j+1))
 need=sorted({l}|{i for a,h in bounds for i in range(a,h+1)})
 rgb={i:decode(cam[i]) for i in need}
 gray={i:cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for i,im in rgb.items()}
 src=A/uid/'object_masks'/(ef+'.npz')
 ref=histogram_pixels(rgb[l],readmask(src,0))
 if not len(ref):return fail('no_reference')
 boxes=c['box'][miss];jobs=[dict(l=k,r=k,ok=np.ones(len(miss),bool),box=boxes) for k in range(len(miss))]
 seg.run([rgb[i] for i in miss],jobs)
 status['requests']=len(jobs)
 masks={};scores={}
 for k,t in enumerate(miss):
  if k not in jobs[k]['key']:continue
  status['sam_ok']+=1
  m,score=jobs[k]['key'][k]
  if nearby(rgb[t],m,ref)<P['min_ref_color_fraction']:continue
  # Reject an overlapping distractor instance if it explains most of the mask.
  if any(ok2[t] and (lambda x,y,X,Y:m[y:Y,x:X].sum()>.55*m.sum())(*box[t].astype(int)) for box,ok2 in c['others']):continue
  masks[t]=m;scores[t]=score
 valid=original.copy();fixed={};pts={}
 def walk(first,last,step):
  m=readmask(src,first-l)
  if m is None or nearby(rgb[first],m,ref)<P['min_ref_color_fraction']:return {}
  points=pick(m);center=raw[first-l].copy();out={}
  for t in range(first+step,last,step):
   if len(points)<P['min_points']:break
   q,good=flow(gray[t-step],gray[t],points)
   if t in masks:
    x,y=np.clip(np.rint(q).astype(int),0,[m.shape[1]-1,m.shape[0]-1]).T
    good&=masks[t][y,x]>0
   if good.sum()<P['min_points']:break
   center=center+np.median(q[good]-points[good],0)
   points=q[good];out[t]=(center.copy(),points.copy())
  return out
 for left,right in bounds:
  fw=walk(left,right,1);bw=walk(right,left,-1)
  for t in fw.keys()&bw.keys()&masks.keys():
   if not s<=t<=b:continue
   x,y=fw[t][0],bw[t][0];mid=(x+y)/2;centroid=np.array(np.where(masks[t])[::-1]).mean(1)
   if norm(x-y)>P['max_center_error_px'] or norm(mid-centroid)>P['max_center_error_px']:continue
   box=c['box'][t]
   if not ((mid>=box[:2])&(mid<box[2:])).all():continue
   raw[t-l]=mid;valid[t-l]=True;fixed[t]=masks[t];pts[t]=(fw[t][1],bw[t][1])
 status['dual_ok']=len(fixed)
 if not fixed:return fail('appearance_identity_or_flow')
 sub=valid[s-l:b-l+1]
 if not sub[0] or not sub[-1] or any(j-i+1>P['max_gap'] for i,j in runs(~sub)):return fail('unresolved_gap')
 updated=dict(tr,mask_validity=valid,representative_track=raw)
 a,result=evidence(c,updated,z)
 if not result or a['reasons'] or result[0]!=parts or (a['start'],a['end'])!=(s,b):return fail('association_or_interval_changed')
 rec=a['arms'][arm]
 if rec['agreement']<P['min_agreement'] or not rec['closed']:return fail('weak_comotion')
 # Each repaired motion segment must remain consistent with gripper displacement, including the two end observations.
 d=raw[s-l:b-l+1]-z[arm+'_tcp_2d'][s:b+1]
 for left,right in bounds:
  lo=max(s,left);hi=min(b,right)
  if not any(lo<=t<=hi for t in fixed):continue
  if norm(d[lo-s:hi-s+1]-d[lo-s]).max()>10:return fail('local_slip')
 out=FIX/uid;out.mkdir(exist_ok=True)
 payload={}
 for t,m in fixed.items():
  payload['frame_'+str(t)]=cv2.imencode('.png',m*255)[1]
  payload['forward_'+str(t)],payload['backward_'+str(t)]=pts[t]
  payload['sam_'+str(t)]=scores[t]
 atomic_npz(out/(ef+'.npz'),**payload,representative_track=raw,mask_validity=valid)
 status.update(arm=arm,start=s,end=b,confidence=float(a['coverage']*rec['agreement']),reason='verified',repaired=sorted(map(int,fixed)))
 return status
def worker(arg):
 gpu,rows=arg;seg=None;log=[]
 for r,wanted in rows:
  u=r['episode_uid'];done=OUT/'state'/(u+'.repair.json')
  if done.exists():log+=load(done);continue
  if seg is None:seg=Segmenter('cuda:'+str(gpu))
  cs=candidates(load(r['annotation_path']));aa=load(A/u/'arm_object_associations.json')
  with np.load(A/u/'eef_tracks.npz') as h:z=dict(h)
  this=[]
  with np.load(A/u/'object_tracks.npz') as f,h5py.File(r['episode_path'],'r') as h:
   for c,a in zip(cs,aa):
    ef=c['effect']
    if ef not in wanted:continue
    assert ef==a['effect_id']
    c['others']=[(q['box'],q['ok']) for q in cs if q['oid']!=c['oid']]
    tr={k:f[ef+'_'+k] for k in ['mask_validity','representative_track']}
    this.append(verify(r,c,a,z,tr,seg,h['vision/cam_head/colors']))
  assert len(this)==len(wanted)
  save(done,this);log+=this
 return log
if __name__=='__main__':
 e=pd.read_parquet(REC/'effects.parquet')
 d=e[e.only_track&e.task.isin(P['tasks'])&e.reason.eq('occlusion_or_identity_gap')].groupby('uid').effect.apply(set).to_dict()
 rows=[(r,d[r['episode_uid']]) for r in episodes() if r['episode_uid'] in d]
 print('Target',len(rows),sum(map(len,d.values())),flush=True)
 with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
  results=sum(pool.map(worker,[(i,rows[i::4]) for i in range(4)]),[])
 save(REP/'repair_results.json',results)
 print(Counter(x['reason'] for x in results),sum(x['requests'] for x in results))
