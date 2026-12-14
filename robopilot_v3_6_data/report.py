from dynamic import *
import pandas as pd
M=O/'manifests';D=O/'reports'
w=pd.read_parquet(M/'windows.parquet')
m=pd.read_parquet(M/'sampling_metadata.parquet')
old=pd.read_parquet(V/'manifests/windows.parquet',columns=['episode_uid','t','left_segments','right_segments','quality'])
assert all(w[c].equals(m[c]) for c in ['episode_uid','t','quality'])
assert (w.episode_uid==old.episode_uid).all() and (w.t==old.t).all()
seg=pd.read_parquet(M/'segments.parquet')
p=w.quality.isin(['Core','Transition']);q=old.quality.isin(['Core','Transition'])
out=pd.crosstab(w.task_name,w.quality)
out['windows']=out.sum(axis=1)
def count(z):return z.groupby(w.task_name).sum().astype(int)
out['v35_guided']=count(q);out['guided']=count(p)
out['guided_pct']=(out.guided/out.windows*100).round(2)
out['dual_arm']=count(p&(w.left_segments>0)&(w.right_segments>0))
out['paired']=count(p&((w.left_segments>1)|(w.right_segments>1)))
obj=(w.left_entity=='OBJECT')|(w.right_entity=='OBJECT')|(w.left_segments>1)|(w.right_segments>1)
out['any_object_path']=count(p&obj)
out['eef_only']=count(p&~obj)
out['guided_episodes']=w[p].groupby('task_name').episode_uid.nunique()
out['episodes']=w.groupby('task_name').episode_uid.nunique()
out['reference']=count(p&(w.left_reference_present|w.right_reference_present))
for h in (16,32):
 done=(~(w.left_segments>0)|m['left_completed_'+str(h)])&(~(w.right_segments>0)|m['right_completed_'+str(h)])
 out['all_paths_done_'+str(h)]=count(p&done)
 out['in_episode_'+str(h)]=count(p&(m.real_actions>=h))
for h in (16,32):
 retired=np.ones(len(w),bool)
 for a in arms:
  live=(w[a+'_segments']>0)&((w.t+h<w[a+'_until'])|(w.t+h<=w[a+'_goal']))
  retired&=~live
 out['retired_all_'+str(h)]=count(p&retired&(m.real_actions>=h))
out['hold']=count(p&(((m.left_role=='hold')&(w.left_segments>0))|((m.right_role=='hold')&(w.right_segments>0))))
out['one_arm_conflict_retained']=count(p&(m.left_conflict|m.right_conflict))
out.to_csv(D/'coverage_by_task.csv')
print(out.sum().drop('guided_pct').to_dict(),out.loc['fold_clothes'].to_dict())
print(out.nsmallest(5,'guided_pct').guided_pct.to_dict())
pd.crosstab(old.quality,w.quality).to_csv(D/'quality_changes.csv')
stats={}
for a in arms:
 assert w[a+'_segments'].max()<=2
 assert not (((w[a+'_segments']==2)|(w[a+'_entity']=='OBJECT'))&~w[a+'_reference_present']).any()
 z=seg.set_index(['episode_uid','id'])
 i=p&(w[a+'_segments']>0)
 sel=w.loc[i,['episode_uid',a+'_plan_id','t',a+'_segments']]
 take=z.loc[pd.MultiIndex.from_frame(sel.iloc[:,:2])]
 assert (take.arm==a).all() and (take.lo.to_numpy()<=sel.t.to_numpy()).all() and (take.lo.to_numpy()<=w.loc[i,a+'_issue'].to_numpy()).all() and (w.loc[i,a+'_issue']<=sel.t).all() and (w.loc[i,a+'_until']>sel.t).all()
 assert (take.next_id.to_numpy()[sel.iloc[:,-1].to_numpy()==2]>0).all()
 key=np.where(w[a+'_segments']==2,'EEF+OBJECT',w[a+'_entity'])
 w[a+'_mode']=np.where(p,key,'OFF')
 stats[a]=pd.crosstab(w.task_name,m[a+'_reason'])
 stats[a].to_csv(D/(a+'_reasons.csv'))
pd.crosstab(w.left_mode,w.right_mode).to_csv(D/'arms.csv')
i=(w.task_name=='fold_clothes')
assert (w[i].left_segments<=1).all() and (w[i].right_segments<=1).all()
g=pd.crosstab(np.where(i&p,m.left_role.where(w.left_segments>0,'off'),'-'),np.where(i&p,m.right_role.where(w.right_segments>0,'off'),'-'))
print(g)
g.drop(index='-',columns='-').to_csv(D/'cloth_roles.csv')
stats=dict(windows=len(w),tasks=len(out),episodes=w.episode_uid.nunique(),segments=len(seg),quality=w.quality.value_counts().to_dict(),
 guided=int(p.sum()),guided_pct=round(p.mean()*100,3),v35_effective=int(q.sum()),v35_to_v36_lost=int((q&~p).sum()),
 newly_guided=int((p&~q).sum()),fold_v35_multi_per_arm=int((i&q&((old.left_segments>1)|(old.right_segments>1))).sum()),
 fold_v36_multi_per_arm=0,fold_v35=int((i&q).sum()),fold_v36=int((i&p).sum()),fold_dual_approach=int(g.loc['approach','approach']),fold_dual_carry=int(g.loc['carry','carry']))
if (O/'state/previous/windows.parquet').exists():
 earlier=pd.read_parquet(O/'state/previous/windows.parquet',columns=['quality','episode_uid','t'])
 assert (w.t==earlier.t).all() and (w.episode_uid==earlier.episode_uid).all()
 prev=earlier.quality.isin(['Core','Transition'])
 stats.update(previous_guided=int(prev.sum()),recovered=int((p&~prev).sum()),downgraded=int((~p&prev).sum()))
 pd.crosstab(earlier.quality,w.quality).to_csv(D/'intent_changes.csv')
(D/'summary.json').write_text(json.dumps(stats,indent=2))
print(stats)
