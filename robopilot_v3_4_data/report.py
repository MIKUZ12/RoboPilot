from shared import *
from collections import Counter
from examples import special
import pyarrow.parquet as pq

def main():
 idx=['episode_uid','t']
 w=pd.read_parquet(MAN/'windows.parquet',columns=idx+['task_name','left_type','right_type','quality','left_reference_present','right_reference_present'])
 cols=['legacy_guided','priority_candidate','conservative_candidate','reason','left_source','right_source','real_actions']
 cols+=[a+'_phase_'+str(h) for a in arms for h in cfg['anchors']]
 m=pd.read_parquet(MAN/'sampling_metadata.parquet',columns=idx+cols)
 original=pd.read_parquet(M/'windows.parquet',columns=idx)
 assert w[idx].equals(m[idx]) and np.array_equal(w[idx].values,original.values) and not w.duplicated(idx).any()
 inter=pd.read_parquet(MAN/'interactions.parquet')
 w['pair']=w.left_type+w.right_type
 q=w.quality;g=q.ne('Replay');cc=w.pair.eq('CC');old=m.legacy_guided
 a=w.pair.str.contains('A');b=w.pair.str.contains('B')
 ref=(w.left_type.eq('B')&w.left_reference_present)|(w.right_type.eq('B')&w.right_reference_present)
 v=m.left_source.eq('v33')|m.right_source.eq('v33');fix=m.left_source.eq('repair')|m.right_source.eq('repair')
 assert (a==(v|fix)).all() and not (g&cc).any()
 p=m.priority_candidate;c=m.conservative_candidate
 anyg=g.groupby(w.episode_uid).transform('any')
 base=~old.groupby(w.episode_uid).transform('any')
 has_future=m.real_actions.ge(16)
 active=False
 for arm in arms:
  active=active | (w[arm+'_type'].eq('B') & ~m[arm+'_phase_16'].isin(['Completed','Padding']))
 metrics=dict(total=~cc|cc,old_guided=old,priority=p,conservative=c,assigned=~cc,formal=g,core=q.eq('Core'),transition=q.eq('Transition'),replay=~g,CC=cc,
    old_A_still_assigned=old&v,old_A_formal=old&v&g,old_A_to_B_only=old&~a&b,old_A_to_CC=old&cc,old_to_replay=old&~g,former_replay_now_formal=~old&g,
    repaired_A=fix,repaired_A_formal=fix&g,repaired_A_new=fix&~v&~old&g,existing_A_former_replay=v&~old&g,
    any_A=a,formal_any_A=a&g,any_B=b,B_ref=b&ref,B_no_ref=b&~ref,formal_any_B=b&g,formal_B_ref=b&g&ref,formal_B_no_ref=b&g&~ref,
    new_B_former_replay=b&~old&g,new_B_ref=b&~old&g&ref,new_B_no_ref=b&~old&g&~ref,
    formal_AB=a&b&g,formal_B_no_A=b&~a&g,formal_B_no_A_ref=b&~a&g&ref,formal_B_no_A_no_ref=b&~a&g&~ref,
    B_completed_by16=b&g&~active&has_future,B_before16_padding=b&g&~has_future,
    formally_guided_no_future_anchor=g&~has_future)
 for name,mask in [('priority',p),('conservative',c),('pure_base',base),('other_pure_base',base&~w.task_name.isin(special)),('base_in_mixed',~base&~old),('additional',~old&~c)]:
  for k,x in [('total',mask),('assigned',mask&~cc),('B',mask&b),('formal',mask&g),('formal_B',mask&g&b),('CC',mask&cc)]:metrics[name+'_'+k]=x
 counts={k:int(x.sum()) for k,x in metrics.items()}
 per=pd.DataFrame(metrics).groupby(w.task_name).sum().astype(int)
 per['coverage_pct']=(100*per.formal/per.total).round(4)
 per['guided_episodes']=w[g].groupby('task_name').episode_uid.nunique().reindex(per.index,fill_value=0)
 for key,mask in [('pure_base',base),('other_pure_base',base&~w.task_name.isin(special)),('whole',~cc|cc)]:
  counts[key+'_episodes']=w.episode_uid[mask].nunique()
  counts[key+'_episodes_guided']=w.episode_uid[mask&g].nunique()
 hist=pd.crosstab(w.pair,q);hist['all']=hist.sum(axis=1);hist['guided']=hist.Core+hist.Transition
 save(REP/'mixed_arm_distribution.json',hist.to_dict('index'))
 per.to_csv(REP/'coverage_by_task.csv')
 causes=Counter();cyc=Counter()
 for r in episodes():
  task=r['task_name'];d=DEST/r['episode_uid'];s=load(d/'candidates.json')
  cyc.update(dict(candidates=s['cycles'],eligible=len(s['events']),priority=s['priority'],priority_eligible=sum(x['priority'] for x in s['events'])))
  for stage,items in [('cycle',s['reject']),('merge',load(d/'merge_exclusions.json'))]:
   for key,n in items.items():causes[task,stage,key]+=n
 for (task,reason),n in w[~g].groupby([w.task_name,m.reason]).size().items():causes[task,'replay_window',reason]=n
 repairs=load(REP/'repair_results.json');review=load(OUT/'configs/visual_review.json')
 for x in repairs:
  why=x['reason'] if x['reason']!='verified' else review[x['uid']+'/'+x['effect']]
  if why!='accept':causes[x['task'],'repair_effect',why]+=1
 pd.DataFrame([(*k,n) for k,n in sorted(causes.items())],columns=['task','unit','reason','count']).to_csv(REP/'remaining_failure_causes.csv',index=False)
 stats=dict(counts=counts,cycles=cyc,plans=inter.source.value_counts().to_dict(),B_with_ref=int((inter.type.eq('B')&inter.reference_present).sum()),adjusted_connectors=int(inter.adjusted_connector.eq(True).sum()),candidate_episodes=int(inter.episode_uid.nunique()),priority_reasons=m.reason[p].value_counts().to_dict(),repair=dict(effects=len(repairs),episodes=len(set(x['uid'] for x in repairs)),requested=sum(x['requests'] for x in repairs),outcomes=Counter(x['reason'] for x in repairs)),quality_reasons=m.reason.value_counts().to_dict(),pair_quality=hist.to_dict('index'))
 save(REP/'guidance_type_distribution.json',stats)
 print(stats)
 print(per.loc[special,['total','assigned','formal','coverage_pct','guided_episodes','B_completed_by16','B_before16_padding']].to_string())
if __name__=='__main__':main()
