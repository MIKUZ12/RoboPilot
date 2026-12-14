"""Keep a pickup reference for the first issued OBJECT plan of a continuous carry."""
from build37 import MAN, REPORT, STATE, write, pa, pq, pd, np
from dynamic import runs, cfg, A, arms
import sys, json, shutil

PEN = 'fill_pen_holder__episode_0000000'
BEFORE = STATE/'pre_reference'
# These paths describe a push, a sweep or a mallet strike. Closing the gripper
# around a tool does not establish that two tool strokes are one transport.
STROKES = ('push_T','sweep_blocks','play_Xylophone')

def objects(w, segments):
    parts = []
    for arm in arms:
        k = arm+'_'
        has_object = (w[k+'segments']==2) | (w[k+'entity']=='OBJECT')
        cols = ['plan_id','issue','segments','reference_present']
        d = w.loc[has_object, ['episode_uid']+[k+c for c in cols]].rename(columns={k+c:c for c in cols})
        d = d.groupby(list(d.columns),sort=False).size().reset_index(name='windows')
        assert not d.duplicated(['episode_uid','plan_id']).any()
        s = segments[segments.arm==arm]
        d = d.merge(s[['episode_uid','id','next_id']],left_on=['episode_uid','plan_id'],
                    right_on=['episode_uid','id'],how='left',validate='1:1')
        d['id'] = np.where(d.segments==2,d.next_id,d.id)
        d = d.drop(columns='next_id').merge(s,on=['episode_uid','id'],how='left',validate='1:1')
        assert d.kind.eq('OBJECT').all() and d.reference.str.len().gt(0).all()
        parts.append(d)
    return pd.concat(parts,ignore_index=True).sort_values(['episode_uid','arm','issue']).reset_index(drop=True)

def classify_refs(plans):
    z = plans.copy()
    bounds = np.full((len(z),2),-1,dtype=int)
    for uid, group in z.groupby('episode_uid',sort=False):
        with np.load(A/uid/'eef_tracks.npz') as raw:
            for arm, block in group.groupby('arm'):
                periods = runs(raw[arm+'_gripper'] < cfg['grip_band'])
                for i in block.index:
                    lo,hi = z.at[i,'lo'],z.at[i,'hi']
                    matches = [(a,b) for a,b in periods if a<=hi and b>=lo]
                    if len(matches)==1:
                        bounds[i] = matches[0]
    z['grip_start'],z['grip_end'] = bounds.T
    center = z.source.eq('grasp_center')
    assert (z.loc[center,'close']==z.loc[center,'grip_start']).all()
    assert (z.loc[center,'last']==z.loc[center,'grip_end']).all()
    z['mask_frame'] = np.where(center,z.reference_frame,z.issue).astype(int)
    z.loc[~z.reference_present,'mask_frame'] = -1
    assert (z.mask_frame<=z.issue).all()
    keys = ['episode_uid','arm','reference','grip_start','grip_end']
    group = z.groupby(keys,sort=False)
    z['first_plan'] = group.plan_id.transform('first')
    z['repeat_center_frame'] = center & z.reference_present & z.duplicated(keys+['source','mask_frame'])
    repeated = z.duplicated(keys+['mask_frame']) & z.reference_present
    later = z.plan_id.ne(z.first_plan)
    stroke = z.task_name.isin(STROKES)
    # Preserve new approaches, uncertain grasps and new contacts. Only expire
    # standalone transport commands issued within the same uninterrupted grip.
    carrying = (z.grip_start>0) & (z.grip_start<=z.issue) & (z.issue<=z.grip_end) & (z.segments==1)
    z['retire'] = later & carrying & ~stroke & z.reference_present
    z['reason'] = np.select(
        [~z.reference_present,stroke,z.grip_start.lt(0),~later,~carrying,repeated,z.mask_frame.lt(z.issue)],
        ['no_reference','stroke','uncertain_grip','first_object','separate_approach','same_mask_frame','earlier_observation'],
        default='new_issue_observation')
    assert not (repeated & ~z.retire).any()
    return z

def carry_tails(w, segments, plans):
    # A temporary EEF fallback must not reintroduce the mask of an object
    # already picked up. Unrelated EEF-only sequences are left untouched.
    keys = ['episode_uid','arm','reference']
    first = plans[(plans.plan_id==plans.first_plan) & (plans.grip_start>0) & ~plans.task_name.isin(STROKES)]
    first = first[keys+['first_plan','issue','grip_start','grip_end']].rename(columns={'issue':'first_issue'})
    parts = []
    for arm in arms:
        k = arm+'_'
        choose = (w[k+'segments']==1) & (w[k+'entity']=='EEF') & w[k+'reference_present']
        d = w.loc[choose,['episode_uid',k+'plan_id',k+'issue']].groupby(['episode_uid',k+'plan_id',k+'issue'],sort=False).size()
        d = d.reset_index(name='windows').rename(columns={k+'plan_id':'id',k+'issue':'issue'})
        d = d.merge(segments[segments.role.eq('carry')],on=['episode_uid','id'],validate='1:1')
        d = d.merge(first,on=keys)
        d = d[(d.issue>d.first_issue)&(d.issue>=d.grip_start)&(d.issue<=d.grip_end)].copy()
        assert d.arm.eq(arm).all() and not d.duplicated(['episode_uid','id']).any()
        d = d.assign(plan_id=d.id,mask_frame=d.issue,retire=True,reference_present=True,reason='eef_carry_tail')
        parts.append(d)
    return pd.concat([plans,*parts],ignore_index=True)

def change(table, w, plans):
    changed = np.zeros(len(w),bool)
    out = table
    for arm in arms:
        k = arm+'_'
        p = plans[plans.arm.eq(arm) & plans.retire]
        by_ep = p.groupby('episode_uid').plan_id.agg(list)
        ids = w[k+'plan_id'].to_numpy()
        drop = np.zeros(len(w),bool)
        for uid,ix in w.groupby('episode_uid',sort=False).indices.items():
            if uid in by_ep:
                drop[ix] = np.isin(ids[ix],by_ep[uid])
        field = k+'reference_present'
        orig = w[field].to_numpy()
        assert orig[drop].all() and drop.sum()==p.windows.sum()
        out = out.set_column(out.schema.get_field_index(field),field,pa.array(orig & ~drop))
        changed |= drop
    for name in table.column_names:
        if not name.endswith('_reference_present'):
            assert table[name].equals(out[name])
    return out,changed

def pilot(w,out):
    from dataset37 import inputs
    for t in (189,215,227,228,260,291,292,305,386,458,583,601,743,836):
        before,after = w.iloc[t].to_dict(),out.slice(t,1).to_pylist()[0]
        assert before['t']==t and before['episode_uid']==PEN
        a,b = inputs(before),inputs(after)
        for f in a.keys()-{'reference_entities','reference_ids','reference_present'}:
            assert np.array_equal(a[f],b[f]),f
        i = int(t!=836)
        assert a['reference_present'][i].any()
        keep = t in [189,215,227,386,583,743]
        assert b['reference_present'][i].any()==keep
        print(t,arms[i],before[arms[i]+'_plan_id'],'ref',keep,'GPM identical',flush=True)

def summary(w,z,out,changed):
    after = out.select(['left_reference_present','right_reference_present']).to_pandas()
    current = w[after.columns]
    p = z[z.retire]
    task = pd.DataFrame(dict(windows=np.ones(len(w),int),before=current.any(axis=1),after=after.any(axis=1),
              left=current.iloc[:,0]&~after.iloc[:,0],right=current.iloc[:,1]&~after.iloc[:,1],
              changed=changed)).groupby(w.task_name).sum()
    counts = p.groupby('task_name').agg(episodes=('episode_uid','nunique'),plans=('plan_id','size'))
    task = task.join(counts).fillna(0).astype(int)
    task.to_csv(REPORT/'reference_by_task.csv')
    cols = ['episode_uid','task_name','arm','plan_id','id','kind','source','issue','reference','grip_start','grip_end',
            'first_plan','mask_frame','reason','windows']
    p[cols].to_csv(REPORT/'reference_retired.csv',index=False)
    same = p[p.repeat_center_frame.eq(True)]
    s = dict(repeated_center_plans=len(same),repeated_center_windows=int(same.windows.sum()),episodes=w.episode_uid.nunique(),tasks=len(task),object_plans=int(z.kind.eq("OBJECT").sum()),changed_tasks=p.task_name.nunique(),
             totals=task.sum().to_dict(),first_plans=int(z.reason.eq('first_object').sum()),
             source=p.groupby('source').windows.agg(['size','sum']).to_dict('index'),
             reason=p.groupby('reason').windows.agg(['size','sum']).to_dict('index'),
             retained_strokes=int(z.reason.eq('stroke').sum()),already_absent=int((~z.reference_present).sum()),
             center_retired=int(p.source.eq('grasp_center').sum()),center_windows=int(p.loc[p.source.eq('grasp_center'),'windows'].sum()))
    (REPORT/'reference_summary.json').write_text(json.dumps(s,indent=2)+'\n')
    print(s,flush=True)

def apply(fresh=False,trial=False):
    src = MAN/'windows.parquet'
    original = BEFORE/src.name
    if not trial and (fresh or not original.exists()):
        BEFORE.mkdir(exist_ok=True)
        tmp=original.with_suffix('.tmp')
        shutil.copyfile(src,tmp)
        tmp.replace(original)
    opts = dict(filters=[('episode_uid','=',PEN)]) if trial else {}
    table = pq.read_table(original if original.exists() else src,**opts)
    w = table.to_pandas()
    segments = pd.read_parquet(MAN/'segments.parquet',**opts)
    z = carry_tails(w,segments,classify_refs(objects(w,segments)))
    out,changed = change(table,w,z)
    if trial:
        pilot(w,out)
        return
    summary(w,z,out,changed)
    write(MAN,'windows',out)

if __name__=='__main__':
    apply(trial='--pilot' in sys.argv)
