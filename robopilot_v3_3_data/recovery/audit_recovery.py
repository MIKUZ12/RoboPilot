"""Read-only diagnosis of V3.3. Run from the dataset root with PYTHONPATH=."""
from common import *
from motion import runs, norm
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
OUT=ROOT/'recovery'
policy=set('fold_clothes fasten_screws pour_liquid_into_cup pour_balls_into_vase play_Xylophone press_by_number deposit_coin'.split())
zero=policy|{'match_and_pick_from_conveyor'}
trackfail={'insufficient_masks','occlusion_or_identity_gap','identity_jump'}
assocfail={'insufficient_joint_evidence','no_closed_grasp_evidence'}
boundfail={'release_not_observable','multiple_grasps_in_one_track','unresolved_handoff','overlap_left','overlap_right'}
def solve(r):
 uid=r['episode_uid'];task=r['task_name'];d=A/uid;n=r['episode_length']
 j=load(r['annotation_path']);subs={s['index']:s for s in j['subtasks']}
 with np.load(d/'eef_tracks.npz') as f:z=dict(f)
 ac=load(d/'arm_object_associations.json');retained=load(d/'interaction_intervals.json')
 reasons=[];events=[]
 with np.load(d/'object_tracks.npz') as f:
  for a in ac:
   ef=a['effect_id'];l,h=a['candidate'];why=set(a['reasons'])
   m=f[ef+'_mask_validity'];xy=f[ef+'_representative_track']
   use=xy[m&np.isfinite(xy).all(1)]
   span=float(norm(np.ptp(use,axis=0))) if len(use)>1 else np.nan
   gap=max([b-i+1 for i,b in runs(~m)] or [0])
   low=('no_resolved_motion_or_hold_only' in why)
   reasons.append(dict(uid=uid,task=task,effect=ef,l=l,h=h,reason='|'.join(sorted(why)),track=bool(why&trackfail),only_track=bool(why) and why<=trackfail and task not in policy,low_motion=low,low_displacement=low and m.mean()>=.9 and gap<=4 and span<15,association=bool(why&assocfail),boundary=bool(why&boundfail),ref=bool(why&{'future_bbox_repair','no_mask_at_issue'}),projection=bool(why&{'projection_invalid','invalid_post_projection'}),veto='deformation_rotation_tool_or_handoff_ambiguous' in why,only_veto=why=={'deformation_rotation_tool_or_handoff_ambiguous'},valid_ratio=float(m.mean()),gap=gap,span_px=span,recorded=any(e['effect_id']==ef for e in retained)))
 # Other-arm motion is measured over the real future, using the two Steer-S1 thresholds.
 t=np.arange(n-1);stop=np.minimum(t+32,n-1);quiet=[]
 for ai,arm in enumerate(arms):
  x=z[arm+'_tcp_3d'];y=z[arm+'_canvas'];g=z[arm+'_gripper']
  proj=z[arm+'_projection_valid']&np.isfinite(x).all(1)&np.isfinite(y).all(1)
  speed=norm(np.diff(x,axis=0,prepend=x[:1]));dist=np.cumsum(speed)
  mx=np.zeros(n-1);ge=np.zeros(n-1,bool)
  for k in range(1,33):
   end=np.minimum(t+k,n-1);mx=np.maximum(mx,norm(x[end]-x[t]));ge|=abs(g[end]-g[t])>.1
  quiet.append((mx<=.01)&(dist[stop]-dist[t]<=.02)&~ge)
  closed=g<.86
  cycles=runs(closed)
  for k,(c,b) in enumerate(cycles):
   release=b+1
   prev=cycles[k-1][1]+1 if k else 0
   nxt=cycles[k+1][0] if k+1<len(cycles) else n
   # Never overlap two same-arm paths. Rest before approach and after retreat is removed.
   lo=(prev+c+1)//2 if k else 0
   hi=(release+nxt-1)//2 if k+1<len(cycles) else n-1
   moving=np.flatnonzero(speed>.001)
   pre=moving[(moving>lo)&(moving<=c)]
   post=moving[(moving>release)&(moving<=hi)]
   if len(pre):
    split=np.flatnonzero(np.diff(pre)>9)
    lo=int(pre[split[-1]+1 if len(split) else 0])-1
   else:lo=c
   if len(post):
    split=np.flatnonzero(np.diff(post)>9)
    hi=int(post[split[0] if len(split) else -1])
   else:hi=min(n-1,release)
   # Link by independently observed boundaries. Do not use object success as an EEF requirement.
   options=[]
   for a,q in zip(ac,reasons):
    rec=a['arms'].get(arm,{})
    matched=abs(rec.get('start',-100)-c)<=5 and abs(rec.get('end',-100)-b)<=5
    tags=[subs[v] for v in a['source_subtasks'] if arm in (subs[v].get('grippers') or [subs[v].get('gripper')])]
    anchor=any(s.get('close_frame') is not None and s.get('release_frame') is not None and abs(s['close_frame']-c)<=5 and abs(s['release_frame']-release)<=5 for s in tags)
    if matched or anchor:options.append((anchor,matched,q))
   q=options[0][2] if len(options)==1 else {}
   observable=c-prev>=3 and nxt-release>=3 and b-c+1>=3
   approach=norm(x[lo:c+1]-x[c]).max()
   retreat=norm(x[b:hi+1]-x[b]).max()
   extent=norm(y[c:b+1]-y[c]).max()
   ok=bool(proj[lo:hi+1].all() and speed[lo+1:hi+1].max(initial=0)<.08 and np.isfinite(g[lo:hi+1]).all())
   basic=bool(observable and ok and approach>=.01 and retreat>=.01 and extent>=8)
   strict=basic and bool(q) and task not in ['press_by_number','play_Xylophone','push_T']
   events.append(dict(uid=uid,task=task,arm=arm,lo=lo,close=c,end=b,release=release,hi=hi,observed=observable,geometry=ok,pre_mm=approach*1000,post_mm=retreat*1000,span_canvas=extent,basic=basic,strict=strict,effect=q.get('effect',''),only_track=strict and q.get('only_track',False),track=strict and q.get('track',False),veto_only=strict and q.get('only_veto',False),reason=q.get('reason','unmatched_or_multiple'),anchor=bool(q and options[0][0]),matched=bool(q and options[0][1]),strong=strict and bool(options[0][0] and options[0][1]),reference_ok=bool(q and not q['ref'] and q['l']<=lo)))
  if task in ['press_by_number','play_Xylophone']:
   # Repeated strikes while holding a tool or a closed gripper are not grasp cycles.
   zz=gaussian_filter1d(x[:,2],.8)
   peaks,pr=find_peaks(-zz,prominence=.01,distance=6)
   for k,i in enumerate(peaks):
    a=max(0,int(i)-12,(int(peaks[k-1])+int(i)+1)//2 if k else 0)
    b=min(n-1,int(i)+12,(int(peaks[k+1])+int(i)-1)//2 if k+1<len(peaks) else n-1)
    if not closed[i] or not proj[a:b+1].all() or min(zz[a:i+1].max(),zz[i:b+1].max())-zz[i]<.01:continue
    if not any(s.get('gripper')==arm and s['start_frame']<=i<=s['end_frame'] for s in subs.values()):continue
    events.append(dict(uid=uid,task=task,arm=arm,lo=a,close=int(i),end=int(i),release=int(i)+1,hi=b,basic=False,strict=False,only_track=False,track=False,veto_only=False,strong=False,reason='tap_candidate',reference_ok=False))
 flags={}
 for key in ['basic','strict','only_track','strong','track','veto_only','tap','strict32','only_track32','strong32','strict_ref','strict_16px']:
  flags[key]=np.zeros((2,n-1),bool)
 for e in events:
  sl=slice(e['lo'],min(n-1,e['hi']+1));a=arms.index(e['arm'])
  for key in ['basic','strict','only_track','strong','track','veto_only']:
   if e[key]:flags[key][a,sl]=True
  if e['reason']=='tap_candidate':flags['tap'][a,sl]=True
  if e['strict'] and e['reference_ok']:flags['strict_ref'][a,sl]=True
  if e['strict'] and e['span_canvas']>=16:flags['strict_16px'][a,sl]=True
  for key in ('strict','only_track','strong'):
   if e[key] and e['hi']-e['lo']>=32:flags[key+'32'][a,e['lo']:e['hi']-31]=True
 clean=np.all(flags['strict32']|np.array(quiet),axis=0)
 out={k:m.any(0) for k,m in flags.items()}
 out['both']=flags['strict'].all(0);out['clean']=clean&out['strict32'];out['clean_only_track']=clean&out['only_track32']
 out['clean_strong']=clean&out['strong32']
 out['projectable32']=np.logical_or.reduce([np.convolve((~z[a+'_projection_valid']).astype(int),np.ones(33,int),mode='full')[32:32+n-1]==0 for a in arms])&(t+32<n)
 return uid,reasons,events,out
def main():
 rows=episodes()
 w=pd.read_parquet(M/'windows.parquet',columns=['episode_uid','task_name','t','bucket','has_plan']).rename(columns={'episode_uid':'uid','task_name':'task'})
 w['base']=w.bucket=='Base-replay';w['pure']=w.groupby('uid').base.transform('all')
 w['group']=np.where(~w.pure,'mixed',np.where(w.task.isin(zero),'eight','other'))
 q=[];e=[];flags={}
 with ProcessPoolExecutor(24) as pool:
  for r,(u,qs,es,fs) in zip(rows,pool.map(solve,rows,chunksize=4)):
   assert u==r['episode_uid']
   q.extend(qs);e.extend(es)
   for k,v in fs.items():flags.setdefault(k,[]).append(v)
 assert list(w[w.t==0].uid)==[r['episode_uid'] for r in rows]
 for k,v in flags.items():w[k]=np.concatenate(v)
 w.to_parquet(OUT/'window_audit.parquet',index=False,compression='zstd')
 meta=w.groupby('uid')[['group']].first()
 for tag,items in [('effects',q),('cycles',e)]:
  a=pd.DataFrame(items).join(meta,on='uid');a.to_parquet(OUT/(tag+'.parquet'),index=False)
  if tag=='effects':
   a.groupby(['group','task']).agg(dict(effect='size',**{k:'sum' for k in ['track','only_track','low_motion','low_displacement','association','boundary','ref','projection','veto','only_veto','recorded']})).to_csv(OUT/'causes.csv')
 b=w[w.base].groupby(['group','task']).agg(dict(uid='nunique',t='size',**{k:'sum' for k in flags})).reset_index()
 b.to_csv(OUT/'tasks.csv',index=False)
 summary={}
 for label,m in [('eight',w.group=='eight'),('other',w.group=='other'),('pure',w.pure),('mixed_base',~w.pure&w.base),('all_base',w.base),('guided',~w.base)]:
  v=w[m];summary[label]=dict(episodes=v.uid.nunique(),windows=len(v),**{k:int(v[k].sum()) for k in flags},strict_episodes=v[v.strict].uid.nunique(),clean_episodes=v[v.clean].uid.nunique())
 save(OUT/'summary.json',summary)
 print(b.query('group=="eight"').to_string(index=False));print(summary)
if __name__=='__main__':main()
