"""Compare by native (episode_uid, t), counting both arms only once."""
from build37 import *
from collections import Counter
import json
def intervals(d,root):
 # Distinguish plans containing an object from actually being in object motion.
 sg=pd.read_parquet(root/'segments.parquet',columns=['episode_uid','arm','id','next_id','lo','kind'])
 motion=np.zeros(len(d),bool);early=motion.copy();hold=motion.copy()
 for arm in arms:
  k=arm+'_'
  paired=d[k+'segments'].eq(2)
  ii=d.index[paired|d[k+'entity'].eq('OBJECT')]
  rows=d.loc[ii,['episode_uid',k+'plan_id','t',k+'goal']].rename(columns={k+'plan_id':'id'})
  z=rows.merge(sg,on=['episode_uid','id'],how='left',sort=False,validate='many_to_one')
  take=z.kind.eq('EEF')
  if take.any():
   q=z.loc[take,['episode_uid','next_id']].rename(columns={'next_id':'id'}).merge(sg,on=['episode_uid','id'],how='left',sort=False)
   assert q.kind.eq('OBJECT').all()
   z.loc[take,'lo']=q.lo.to_numpy()
  assert z.lo.notna().all()
  motion[ii]|=((z.t>=z.lo)&(z.t<z[k+'goal'])).values
  early[ii]|=(z.t<z.lo).values
  hold[ii]|=(z.t>=z[k+'goal']).values
 return motion,early,hold

def report():
 old=pd.read_parquet(BASE/'windows.parquet')
 w=pd.read_parquet(MAN/'windows.parquet')
 assert old[['episode_uid','t']].equals(w[['episode_uid','t']])
 def flags(q):
  obj=(q.left_entity=='OBJECT')|(q.right_entity=='OBJECT')|(q.left_segments==2)|(q.right_segments==2)
  ok=q.quality.isin(['Core','Transition'])
  assert (ok==((q.left_plan_id>0)|(q.right_plan_id>0))).all()
  return obj,ok
 a,x=flags(old);b,y=flags(w)
 s=pd.read_csv(REPORT/'segments.csv')
 live=s[s.issued>0]
 pts=np.zeros(len(w),bool);has=pts.copy()
 armflags={};phase={}
 baseid=w.groupby('episode_uid',sort=False).indices
 for arm in arms:
  k=arm+'_'
  ids=w[k+'plan_id'].to_numpy()
  cur=live[live.arm==arm]
  sel=np.zeros(len(w),bool)
  for uid,z in cur.groupby('uid'):
   ix=baseid[uid];sel[ix]=np.isin(ids[ix],z.id)
  pair=w[k+'segments'].to_numpy()==2
  if pair.any():
   sub=pd.read_parquet(MAN/'segments.parquet',columns=['episode_uid','arm','id','next_id'])
   for uid,g in sub[(sub.arm==arm)&(sub.next_id>0)&(sub.episode_uid.isin(cur.uid))].groupby('episode_uid'):
    ix=baseid[uid];other=g[g.next_id.isin(cur[cur.uid==uid].id)]
    sel[ix]|=pair[ix]&np.isin(ids[ix],other.id)
  assert sel.sum()==cur.issued.sum()
  pts|=sel;has|=sel&w[k+'reference_present'].to_numpy()
  armflags[arm]=sel
  phase[arm]=dict(issued=int(sel.sum()),old_eef=int((sel&(old[k+'entity']=='EEF')&(old[k+'segments']==1)).sum()))
 out=pd.DataFrame(dict(windows=1,guided36=x,guided37=y,object36=a,object37=b,new_object=~a&b,lost_object=a&~b,
                        guided_gain=~x&y,guided_loss=x&~y,center=pts,center_ref=has))
 o0,_,_=intervals(old,BASE);o1,early,hold=intervals(w,MAN)
 assert np.array_equal(o1|early|hold,b)
 out['object_interval36']=o0;out['object_interval37']=o1
 out['gain_in_object_interval']=~a&b&o1
 out['gain_anticipatory']=~a&b&~o1&early
 out['gain_goal_hold']=~a&b&~o1&~early&hold
 out['lost_object_interval']=o0&~o1
 task=out.groupby(w.task_name).sum()
 task.to_csv(REPORT/'coverage_by_task.csv')
 decisions=pd.read_csv(REPORT/'grasp_decisions.csv')
 pd.crosstab(decisions.task,decisions.reason).to_csv(REPORT/'reasons.csv')
 oldcase=pd.read_csv(BASE.parent/'reports/decisions.csv')
 cases=oldcase[oldcase.status=='eef_fallback'][['case','task','uid','arm','effect','lo','hi','issued']].copy()
 def review(r):
  ix=baseid[r.uid][r.lo:r.hi]
  z=live[(live.uid==r.uid)&(live.arm==r.arm)&(live.lo<r.hi)&(live.hi>r.lo)&(live.prior_source=='review_fallback')]
  ids=w[r.arm+'_plan_id'].to_numpy()[ix]
  count=int(np.isin(ids,z.id).sum())
  if z.paired.any():
   seq=load(ANN/(r.uid+'.json'))['segments']
   valid=[s['id'] for s in seq if s['next_id'] in z.id.values]
   count+=int((np.isin(ids,valid)&(w[r.arm+'_segments'].values[ix]==2)).sum())
  if count:why='recovered'
  else:
   log=load(STATE/(r.uid+'.json'))
   reasons=[d['reason'] for d in log['events'] if d['lo']<r.hi and d['hi']>r.lo and d['arm']==r.arm]
   why='/'.join(sorted(set(reasons))) if reasons else ('special_policy' if log['status']=='special_policy' else 'no_matching_carry')
   if why=='accepted':why='no_issued_overlap'
  return pd.Series(dict(recovered_windows=count,same_effect=bool(count and (z.reference==r.effect).all()),decision=why))
 cases=cases.join(cases.apply(review,axis=1))
 cases.to_csv(REPORT/'fallbacks_228.csv',index=False)
 res=dict(total=task.sum().to_dict(),tasks=len(task),episodes=len(baseid),changed=int(w[w.refined].episode_uid.nunique()),
   quality=w.quality.value_counts().to_dict(),old_quality=old.quality.value_counts().to_dict(),arm=phase,
   recovered_cases=int(cases.recovered_windows.gt(0).sum()),recovered_same_effect=int(cases.same_effect.sum()),
   reasons=decisions.reason.value_counts().to_dict(),affected_tasks=int((task.center>0).sum()),
   segments=len(s),effective=len(live),missing_reference=int(live.reference_frame.lt(0).sum()),
   retired_reference=load(REPORT/'reference_summary.json')['center_retired'],
   no_reference=int(live.reference_frame.lt(0).sum())+load(REPORT/'reference_summary.json')['center_retired'],
   future_observed=int(live.masked_targets.sum()),future_expected=int(live.active_targets.sum()))
 (REPORT/'summary.json').write_text(json.dumps(res,indent=2))
 print(res)
 print(task.loc[['deposit_coin','fasten_screws','fill_pen_holder','play_stacking_toy','build_tower','pour_liquid_into_cup']].to_string())
if __name__=='__main__':report()
