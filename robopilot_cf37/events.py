"""Use the released simulator measurements to identify independent carry intervals."""
from .physics import observed,project
from .reader import D,episodes
from geometry import geometry
from dynamic import cfg,runs,norm,arms,motion
from general import parts
import numpy as np,json,h5py,yaml
C=yaml.safe_load((D.parent/'robopilot_v3_7_data/configs/grasp.yaml').read_text())
def tracks(z):
 return {a:tuple(z[a+'_'+k] for k in ('canvas','tcp_3d','gripper','path_valid')) for a in arms}
def evidence(task,raw,arm,obs):
 xy,p,g,pv=raw[arm];found=[]
 if task in ('fold_clothes','play_Xylophone','press_by_number'):return found
 for close,last in runs(g<cfg['grip_band']):
  if close<1 or last-close<4:continue
  for name,q in obs.items():
   slide=task=='push_T' or name=='keyboard'
   d=norm(p-q)
   dp=np.diff(p,axis=0);dq=np.diff(q,axis=0)
   dot=(dp*dq).sum(1)/(norm(dp)*norm(dq)+1e-9)
   # Use in-world velocities and stable relative separation to avoid button
   # presses, free fall and unrelated moving props. Never infer a grasp from closure alone.
   near=.165 if slide else .12 if task=='insert_tubes' else .095
   ok=(motion(p)&(norm(dq)>.0008)&(dot>C['min_cosine'])&(d[:-1]<near)&(d[1:]<near))
   support=np.flatnonzero(ok[close:last])+close
   if len(support)<C['min_steps']:continue
   split=[i+1 for i,(j,k) in enumerate(zip(support,support[1:])) if k-j>cfg['support_rest'] or (k-j>4 and motion(p[j+1:k+1]).sum()>3)]
   for ids in np.split(support,split):
    if len(ids)<C['min_steps']:continue
    l,h=int(ids[0]),int(ids[-1])+1
    strength=len(ids)/int(motion(p[l:h+1]).sum())
    if strength<C['min_agreement'] or norm(dp[l:h]).max()>cfg['jump_m']:continue
    if task=='insert_tubes' and np.ptp(d[l:h+1])>.008:continue
    # Reissue only after the last invalid projection. Never invent an endpoint at an image edge.
    if not pv[l:h+1].all():
     ids=ids[ids>l+np.flatnonzero(~pv[l:h+1])[-1]]
     if len(ids)<C['min_steps']:continue
     l=int(ids[0])
     strength=len(ids)/int(motion(p[l:h+1]).sum())
     if strength<C['min_agreement']:continue
    if norm((xy[l:h+1]-xy[l])*[2,1.875]).max()<C['min_motion_px']:continue
    if not slide and (np.ptp(d[l:h+1])>.03 or np.max(np.abs(norm(dp[ids])-norm(dq[ids])))>.02):continue
    if not slide and task!='match_and_pick_from_conveyor' and np.ptp(q[l:h+1,2])<.008:continue
    if task=='match_and_pick_from_conveyor' and np.ptp(q[l:h+1,2])<cfg['belt_lift_m']:continue
    found.append(dict(arm=arm,lo=l,hi=h,close=close,last=last,object=name,slide=slide,agreement=strength,matched_steps=len(ids)))
 return found
def movements(row):
 task=row['task_name'];uid=row['episode_uid']
 with h5py.File(row['episode_path']) as f:
  z=geometry(f);obs=observed(f);ev=json.loads(f.attrs['cf_result'])['events']
 n=row['episode_length'];assert json.loads(z['camera_metadata'])['stable']
 for a in arms:
  uv=z[a+'_canvas'];size=np.array([320,256])
  z[a+'_path_valid']=(z[a+'_depth']>0)&np.isfinite(uv).all(1)&((uv+.5>=-.25*size)&(uv+.5<1.25*size)).all(1)
 raw=tracks(z);uv={k:project(z,p) for k,p in obs.items()}
 cand=[s for a in arms for s in evidence(task,raw,a,obs)]
 def conflict(s,v):
  return s is not v and (s['arm']==v['arm'] or s['object']==v['object']) and max(v['lo'],s['lo'])<min(v['hi'],s['hi'])
 good=[s for s in cand if not any(conflict(s,v) for v in cand)]
 seq=[]
 for arm in arms:
  xy,p,g,pv=raw[arm];mv=motion(p)
  assert len(p)==n and np.isfinite(p).all() and np.isfinite(g).all()
  hits=sorted([s for s in good if s['arm']==arm],key=lambda s:s['lo'])
  def append(a,b,role,unit,**kw):
   if b<=a:return
   i=len(seq)+1
   seg=dict(id=i,sid='cf'+str(i),arm=arm,lo=int(a),hi=int(b),role=role,kind='EEF',unit=unit,source='actual_tcp',reference='',ref_start=-1,reference_frame=-1,next_id=0,confidence=.9,uncertain=False)
   seg.update(kw);seg['extended_projection']=seg['source']!='verified_track';seq.append(seg)
  def free(l,h,after,before):
   if h<=l:return
   breaks={i for a,b in runs(g<cfg['grip_band']) if b-a+1>=cfg['min_hold'] for i in [a,b+1] if l<i<h}
   if task=='play_Xylophone':
    breaks.update(int(i)+1 for _,i in ev if l<int(i)+1<h and arm=='left')
   rests=[]
   for u,v in runs(~mv[l:h]):
    if v-u+1>=cfg['rest']:
     cuts=[l+u]+sorted(q for q in breaks if l+u<q<l+v+1)+[l+v+1]
     rests.extend(zip(cuts,cuts[1:]))
   group=arm+'_'+str(l)
   for a,b in parts(xy[l:h+1],pv[l:h+1],l,h,breaks,rests,True):
    if not mv[a:b].any():continue
    role='free_motion';unit=arm+'_'+str(a)
    if before and h-b<cfg['support_rest'] and not mv[b:h].any():role='approach';unit=before['unit']
    elif after and a-l<cfg['support_rest'] and not mv[l:a].any():role='withdraw';unit=after['unit']
    elif task=='fold_clothes':
     role='carry' if g[a]<cfg['grip_band'] else 'free_motion'
     unit=arm+'_cloth_'+str(sum(i<=a for i in breaks))
    elif task=='play_Xylophone' and g[a]<cfg['grip_band']:
     role='strike_down' if p[b,2]<p[a,2] else 'strike_up'
     unit=arm+'_note_'+str(sum(int(i)+1<=a for _,i in ev))
    elif g[a]<cfg['grip_band']:
     unit=arm+'_closed_'+str(sum(i<=a for i in breaks))
    append(a,b,role,unit,uncertain=task in ('fold_clothes','play_Xylophone'))
  l=0;prev=None
  for j,s in enumerate(hits):
   a,b=s['lo'],s['hi'];s['unit']=arm+'_effect_'+str(j);free(l,a,prev,s)
   z['uv_'+s['object']]=uv[s['object']]
   pair=0
   if seq and seq[-1]['arm']==arm and seq[-1]['role']=='approach':
    v=seq[-1];i=v['hi']
    if i<=s['close']<=a and a-i<cfg['support_rest'] and not mv[i:a].any() and norm(xy[i:a+1]-xy[i]).max()<=cfg['rdp_px'] and pv[v['lo']:a+1].all() and norm(np.ptp(xy[v['lo']:i+1],axis=0))>=cfg['min_path_px'] and task!='match_and_pick_from_conveyor':pair=v['id']
   ef='ref'+str(len(seq)+1)
   append(a,b,'object',s['unit'],kind='OBJECT',source='verified_track' if s['slide'] else 'grasp_center',
          reference=ef,close=s['close'],last=s['last'],instance=s['object'],pair=pair,
          confidence=.8,uncertain=True,agreement=s['agreement'],matched_steps=s['matched_steps'],original_contact=a)
   prev=s;l=b
  free(l,n-1,prev,None)
 return seq,z
if __name__=='__main__':
 from collections import Counter
 from concurrent.futures import ProcessPoolExecutor
 def test(row):
  seq,z=movements(row)
  return row['task_name'],sum(x['kind']=='OBJECT' for x in seq),sum(bool(x.get('pair')) for x in seq),len(seq)
 stats=Counter();pairs=Counter()
 with ProcessPoolExecutor(6) as pool:
  for t,k,m,n in pool.map(test,episodes()):stats[t]+=k;pairs[t]+=m
 print(stats,sum(stats.values()),sum(pairs.values()))
