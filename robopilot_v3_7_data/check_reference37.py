"""Compare changed references, real loader outputs and future targets at plan boundaries."""
from reference37 import BEFORE,MAN,REPORT,arms,PEN,pd,np,pq,json
from dataset37 import RefinedDataset,inputs,task_reader,NATIVE,torch
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

def compare(batch):
    counts=Counter()
    for uid,group in batch:
        ix=index[uid]
        for plan in group.itertuples():
            i=arms.index(plan.arm)
            k=plan.arm+'_'
            ids=previous[k+'plan_id'].values[ix]
            steps=np.flatnonzero(ids==plan.plan_id)
            assert len(steps)==plan.windows
            assert previous[k+'reference_present'].values[ix[steps]].all()
            assert not current[k+'reference_present'].values[ix[steps]].any()
            assert plan.grip_start<=plan.issue<=plan.grip_end and plan.mask_frame<=plan.issue
            first=ix[ids==plan.first_plan]
            assert len(first) and np.array_equal(previous[k+'reference_present'].values[first],current[k+'reference_present'].values[first])
            counts['plans']+=1
            for t in np.unique(steps[[0,len(steps)//2,-1]]):
                pos=ix[t]
                old,new=previous.iloc[pos].to_dict(),current.iloc[pos].to_dict()
                x,y=inputs(old),inputs(new)
                for f in x.keys()-{'reference_entities','reference_present','reference_ids'}:
                    assert np.array_equal(x[f],y[f]),(uid,t,f)
                for j,arm in enumerate(arms):
                    removed=old[arm+'_reference_present'] and not new[arm+'_reference_present']
                    for f in ['reference_entities','reference_present','reference_ids']:
                        if removed:
                            assert x[f][j].any() and not y[f][j].any(),(uid,t,arm,f)
                        else:assert np.array_equal(x[f][j],y[f][j])
                counts['samples']+=1
                counts['future_active_mask_anchors']+=int(y['future_gpm_valid'][:,i,-1].any((1,2)).sum()) if plan.kind=='OBJECT' else 0
    return counts

def check():
    global previous,current,index
    a,b=[pq.read_table(path/'windows.parquet') for path in (BEFORE,MAN)]
    assert a.schema==b.schema
    for k in a.column_names:
        if not k.endswith('_reference_present'):assert a[k].equals(b[k]),k
    previous,current=a.to_pandas(),b.to_pandas()
    index=current.groupby('episode_uid',sort=False).indices
    p=pd.read_csv(REPORT/'reference_retired.csv')
    for arm in arms:
        flag=arm+'_reference_present'
        assert not (current[flag]&~previous[flag]).any()
        assert int((current[flag]!=previous[flag]).sum())==p.loc[p.arm==arm,'windows'].sum()
    assert not p.duplicated(['episode_uid','arm','plan_id']).any()
    groups=list(p.groupby('episode_uid',sort=False))
    with ProcessPoolExecutor(2) as pool:
        counts=sum(pool.map(compare,[groups[i:i+20] for i in range(0,len(groups),20)]),Counter())
    ds=RefinedDataset()
    ix=ds.table.select(['episode_uid','t']).to_pandas().groupby('episode_uid').indices
    tasks=set()
    candidates=p[p.episode_uid.isin(ix)].drop_duplicates(['task_name','kind'])
    examples=[(PEN,t) for t in (189,227,228,260,292,305,386,458,583,601,743,836)]
    for s in candidates.itertuples():
        uid=s.episode_uid
        t=int(np.flatnonzero(current[s.arm+'_plan_id'].values[index[uid]]==s.plan_id)[0])
        examples.append((uid,t))
    for uid,t in examples:
        r=current.iloc[index[uid][t]].to_dict()
        sample=ds[int(ix[uid][t])]
        for name,val in inputs(r).items():assert np.array_equal(sample[name].numpy(),val)
        reader,lookup=task_reader(r['task_name'])
        raw=reader._build_sample(lookup[uid.split('__')[-1]],t)
        for field in NATIVE:
            if torch.is_tensor(raw[field]):assert torch.equal(sample[field],raw[field])
            elif field=='video':assert all(np.array_equal(u,v) for u,v in zip(raw[field],sample[field],strict=True))
            else:assert np.array_equal(raw[field],sample[field])
        tasks.add(r['task_name'])
    counts.update(native_samples=len(examples),native_tasks=len(tasks),aligned_windows=len(current))
    (REPORT/'reference_checks.json').write_text(json.dumps(dict(counts),indent=2)+'\n')
    print(counts)

if __name__=='__main__':check()
