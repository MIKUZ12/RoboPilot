from entities import *
from concurrent.futures import ProcessPoolExecutor

def verify_uid(uid):
    sc=Sequence(uid)
    counts=Counter()
    seen={}
    # Validate new joins, legal references, ordered correspondences, and shared effects.
    for pid,p in sc.schedule.items():
        items=sc.static[pid]['segments']
        assert len(items)==len(p['times'])
        for item,b in zip(items,p['times']):
            ef=item['reference']
            if ef:
                early=p.get('early',{}).get(ef)
                if early:
                    m=cv2.imread(str(OUT/uid/early),0)
                    assert any(x['reason']=='accepted' and x['file']==early and x['issue']==p['issue'] for x in load(OUT/uid/'early.json'))
                else:
                    rf=sc.refs[ef]['reference_frame']
                    assert rf<=p['issue'];m=sc.mask(ef,rf)
                assert m is not None and m.any(),(uid,ef)
                counts['checked_references']+=1
            prefix=b['sid']+'_curve_'
            v=sc.pm[prefix+'valid'];arc=sc.pm[prefix+'arc'];ix=sc.pm[prefix+'indices']
            assert np.all(np.diff(arc)>=0) and ix[0]==0 and ix[-1]==len(arc)-1 and len(arc)==len(v)
            if item['entity']=='OBJECT':
                if ef in seen:
                    peer,lo,hi=seen[ef];start=max(b['lo'],lo);end=min(b['hi'],hi)
                    assert start<=end
                    ids=sorted([peer,pid]);frame=(start+end)//2
                    out,ok=sc.gpm(ids,frame)
                    objidx=[next(k for k,t in enumerate(sc.schedule[i]['times']) if t['sid']==b['sid']) for i in ids]
                    i,j=objidx
                    for l,r in [(i,j),(-1,-1)]:
                        assert np.array_equal(out[0,l],out[1,r]) and np.array_equal(ok[0,l],ok[1,r])
                    counts['verified_shared_effects']+=1
                seen[ef]=(pid,b['lo'],b['hi'])
    counts.update(load(OUT/uid/'exclusions.json'))
    return counts

def main():
    keys=['episode_uid','t']
    w=pd.read_parquet(INDEX/'windows.parquet')
    cols=keys+['quality','v34_no_plan','v34_quality','real_actions','reason']
    for a in arms:
        cols.extend([a+'_entity',a+'_within_plan_switch',a+'_recovered_motion'])
        for h in H:
            cols.extend([a+'_'+k+'_'+str(h) for k in ('active_valid','path_valid','remaining')])
    m=pd.read_parquet(INDEX/'sampling_metadata.parquet',columns=cols)
    prior=pd.read_parquet(OLD/'windows.parquet',columns=keys+['quality','left_type','right_type'])
    assert w[keys].equals(m[keys]) and w[keys].equals(prior[keys]) and not w.duplicated(keys).any()
    assert w.quality.equals(m.quality) and m.v34_quality.equals(prior.quality)
    assert m.v34_no_plan.equals(prior.left_type.eq('C')&prior.right_type.eq('C'))
    plans=pd.read_parquet(INDEX/'plans.parquet');seg=pd.read_parquet(INDEX/'segments.parquet')
    assert plans.n_segments.sum()==len(seg)
    multi=plans[plans.n_objects>=2]
    both=pd.Series(False,index=w.index)
    for a in arms:
        k=w.episode_uid+'#'+w[a+'_plan_id'].fillna('')
        both|=k.isin(multi.episode_uid+'#'+multi.plan_id)
    core=w.quality.eq('Core');trans=w.quality.eq('Transition');conflict=w.quality.eq('Conflict')
    no=w.quality.eq('NoGuidance');applied=~no;regular=core|trans
    assert ((w.left_segments+w.right_segments>0)==applied).all()
    assert not (no&~m.v34_no_plan).any()
    exists=[];remaining=[]
    for h in H:
        exists.append(m[[a+'_'+k+'_'+str(h) for a in arms for k in ('path_valid','active_valid')]].any(axis=1))
        remaining.append(m[[a+'_remaining_'+str(h) for a in arms]].any(axis=1))
    live=exists[0]|exists[1];rem=remaining[0]|remaining[1]
    before=m.v34_quality!='Replay';legacy=(~before)&~m.v34_no_plan
    genuine=(m.left_recovered_motion|m.right_recovered_motion)
    object_path=w.left_plan_type.isin(['MIXED','OBJECT'])|w.right_plan_type.isin(['MIXED','OBJECT'])
    metrics=dict(total=no|applied,v34_assigned=~m.v34_no_plan,v34_regular=before,assigned=applied,core=core,transition=trans,regular=regular,
        conflict=conflict,no_guidance=no,object_plan=object_path,eef_only=applied&~object_path,dual_plan=(w.left_segments>0)&(w.right_segments>0),
        multi_object=both,multi_object_regular=both&regular,ordered_multi_segment=(w.left_segments>1)|(w.right_segments>1),
        internal_switch=m.left_within_plan_switch|m.right_within_plan_switch,
        any_gpm=live,two_anchors=exists[0]&exists[1],any_remaining=rem,regular_gpm=live&regular,regular_remaining=rem&regular,
        actual_new_motion=genuine,old_none_recovered=m.v34_no_plan&applied,old_none_regular=m.v34_no_plan&regular,
        prior_replay_plan=legacy,prior_replay_plan_regular=legacy&regular,prior_regular_conflict=before&conflict,
        eef_current=(m.left_entity=='EEF')|(m.right_entity=='EEF'),object_current=(m.left_entity=='OBJECT')|(m.right_entity=='OBJECT'))
    by=pd.DataFrame(metrics).groupby(w.task_name).sum().astype(int)
    for name in ['assigned','regular','any_remaining']:
        by[name+'_pct']=(by[name]/by.total*100).round(4)
        by[name+'_episodes']=w[metrics[name]].groupby('task_name').episode_uid.nunique().reindex(by.index,fill_value=0)
    by.to_csv(REPORT/'coverage_by_task.csv')
    pd.crosstab(w.left_plan_type,w.right_plan_type).to_csv(REPORT/'arm_plan_types.csv')
    pd.crosstab(m.left_entity,m.right_entity).to_csv(REPORT/'arm_active_entities.csv')
    pd.crosstab(w.task_name,m.reason).to_csv(REPORT/'quality_reasons.csv')
    pd.crosstab(np.where(m.v34_no_plan,'C/C',m.v34_quality),w.quality).to_csv(REPORT/'migration.csv')
    plans.pattern.value_counts().to_csv(REPORT/'sequences.csv')
    sums=Counter()
    with ProcessPoolExecutor(14) as pool:
        for count in pool.map(verify_uid,w.episode_uid.unique(),chunksize=8):sums.update(count)
    stats=dict(counts={k:int(v.sum()) for k,v in metrics.items()},episodes=len(w.episode_uid.unique()),tasks=len(by),plans=len(plans),segments=len(seg),
        assigned_episodes=int(by.assigned_episodes.sum()),regular_episodes=int(by.regular_episodes.sum()),
        plan_length=plans.n_segments.value_counts().sort_index().to_dict(),max_points=int(seg.points.max()),
        segment_types=seg.entity.value_counts().to_dict(),segment_source=seg.source.value_counts().to_dict(),
        multi_plans=len(multi),multi_tasks=multi.task_name.nunique(),multi_episodes=multi.episode_uid.nunique(),
        reasons=m.reason.value_counts().to_dict(),checks=sums,
        early=Counter(x['reason'] for x in load(REPORT/'early_results.json')))
    save(REPORT/'summary.json',stats)
    print(stats)
if __name__=='__main__':main()
