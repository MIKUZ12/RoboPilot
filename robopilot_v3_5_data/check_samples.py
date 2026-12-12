import argparse
import torch
from entities import *
from entity_dataset import EntityDataset,collate,NATIVE,task_reader
import pyarrow.parquet as pq

def verify(pilot):
    d=HERE/'state'/'pilot' if pilot else INDEX
    w=pd.read_parquet(d/'windows.parquet')
    for a in arms:
        col=a+'_plan_id';w[col]=w[col].astype(object).where(w[col].notna(),None)
    m=pd.read_parquet(d/'sampling_metadata.parquet',columns=['episode_uid','t','left_entity','right_entity','left_entity_16','right_entity_16','left_entity_32','right_entity_32','left_active_valid_16','left_active_valid_32','right_active_valid_16','right_active_valid_32','left_path_valid_16','left_path_valid_32','right_path_valid_16','right_path_valid_32','left_recovered_motion','right_recovered_motion','joint_new_intent_ratio','real_actions','v34_no_plan'])
    assert w[['episode_uid','t']].equals(m[['episode_uid','t']])
    dataset=EntityDataset(manifest=d/'windows.parquet')
    assert len(dataset)==len(w)
    picks={}
    for uid,g in w.groupby('episode_uid' if pilot else 'task_name',sort=False):
        if not pilot and uid not in ('press_by_number','fasten_screws','fill_pen_holder','play_Xylophone','match_and_pick_from_conveyor'):continue
        ix=g[(g.left_segments+g.right_segments)>0].index
        picks[uid]=int(ix[len(ix)//2] if len(ix) else g.index[0])
    def pick(label,mask):
        ix=np.flatnonzero(mask)
        if len(ix):picks[label]=int(ix[len(ix)//2])
    pick('none',w.quality=='NoGuidance')
    pick('tail',(m.real_actions==1)&(w.quality!='NoGuidance'))
    pick('cross',m.joint_new_intent_ratio>0)
    pick('recovered',m.v34_no_plan&(w.quality!='NoGuidance'))
    pick('long',w.left_segments==w.left_segments.max())
    pick('both_objects',(m.left_entity=='OBJECT')&(m.right_entity=='OBJECT'))
    for a in arms:
        pick(a+'_switch',(m[a+'_entity']=='EEF')&(m[a+'_entity_16']=='OBJECT'))
        pick(a+'_release',(m[a+'_entity']=='OBJECT')&(m[a+'_entity_16']=='EEF'))
        pick(a+'_occlusion',(m[a+'_entity_16']=='OBJECT')&~m[a+'_active_valid_16'])
        pick(a+'_later',(m[a+'_entity_16']=='COMPLETED')&(m.joint_new_intent_ratio>0)&(w[a+'_segments']>0))
    lookup={(uid,0):int(i) for i,uid in w.loc[w.t==0,'episode_uid'].items()}
    plans=pd.read_parquet(d/'plans.parquet')
    for row in plans[plans.n_objects>1].head(3).itertuples():
        obj=[z for z in side(row.episode_uid).schedule[row.plan_id]['times'] if z['sid'].startswith('obj_')]
        name='multiple_'+str(row.Index)
        picks[name]=lookup[row.episode_uid,0]+row.issue
        picks[name+'_second']=lookup[row.episode_uid,0]+min(obj[1]['lo'],side(row.episode_uid).n-2)
    passed=Counter();samples={};log={}
    for key,i in picks.items():
        r=w.iloc[i];u=r.episode_uid;t=int(r.t);meta=m.iloc[i]
        raw=dataset[i];sc=side(u);ids=[r[a+'_plan_id'] for a in arms]
        native,lookup=task_reader(r.task_name)
        orig=native._build_sample(lookup[u.split('__')[-1]],t)
        for k in NATIVE:
            x,y=raw[k],orig[k]
            if torch.is_tensor(x):assert torch.equal(x,y),k
            elif isinstance(x,list):assert len(x)==len(y) and all(np.array_equal(q,b) for q,b in zip(x,y)),k
            else:assert x==y
        passed['native']+=1
        assert raw['action'].shape==(32,80) and len(raw['video'])==9
        assert set(raw)==set(NATIVE)|{'entity_plans','entity_paths','entity_present','point_present','entity_types','plan_present','reference_present','reference_entities','reference_ids','future_gpm_target','future_gpm_valid'}
        target=raw['future_gpm_target'];valid=raw['future_gpm_valid']
        assert not valid[:,:,:,32:].any() and not target[~valid].any()
        assert raw['entity_present'].equal(raw['point_present'].any(-1))
        assert raw['reference_present'].equal(raw['reference_entities'].flatten(2).any(-1))
        flat=target.flatten(0,1)
        assert torch.equal(torch.pixel_shuffle(torch.pixel_unshuffle(flat,2),2),flat)
        for ai,(a,pid) in enumerate(zip(arms,ids)):
            if not pid:
                assert not valid[:,ai].any() and not raw['entity_present'][ai].any()
                passed['no_guidance_arm']+=1;continue
            entry=sc.schedule[pid]
            assert entry['issue']<=t<=entry['until']
            idx=i-t+entry['issue']
            first=w.iloc[idx];assert first.episode_uid==u and first[a+'_plan_id']==pid
            init=sc.inputs([first[ar+'_plan_id'] for ar in arms])
            ns=len(entry['times'])
            for k in ['entity_plans','reference_entities','entity_types','reference_ids']:
                assert np.array_equal(init[k][ai,:ns],raw[k][ai,:ns].numpy())
            passed['static_arm']+=1
            for z,h in enumerate(H):
                ft=t+h
                assert bool(valid[z,ai,-1].any())==meta[a+'_active_valid_'+str(h)],(u,t,h,a)
                assert bool(valid[z,ai,:-1].any())==meta[a+'_path_valid_'+str(h)]
                if ft>=sc.n:
                    assert not valid[z,ai].any();passed['padded']+=1;continue
                if ft<sc.n-1 and w.iloc[i+h][a+'_plan_id'] not in [pid,None]:
                    assert not target[z,ai,:-1].any()
                    passed['next_plan_excluded']+=1
                for j,b in enumerate(entry['times']):
                    v=valid[z,ai,j];y=target[z,ai,j]
                    if ft<b['lo']:
                        assert y.equal(raw['entity_plans'][ai,j]);passed['untouched']+=1
                    elif ft>b['hi']:
                        assert v[:32].all() and not y.any();passed['completed']+=1
                    elif not v.any():
                        assert not valid[z,ai,-1].any();passed['occluded']+=1
                    else:assert y.any();passed['in_progress']+=1
        if key in ('none','long','recovered','cross'):samples[key]=raw
        log[key]=dict(index=i,uid=u,t=t,ids=ids)
    batch=collate(list(samples.values()))
    for i,s in enumerate(samples.values()):
        assert batch['future_gpm_valid'][i,:,:,-1].equal(s['future_gpm_valid'][:,:,-1])
        assert batch['action_mask'][i].equal(s['action_mask'])
    assert passed['next_plan_excluded'] and passed['completed'] and passed['untouched']
    save(REPORT/('pilot_checks.json' if pilot else 'loader_checks.json'),dict(checks=passed,rows=log))
    print(passed)
if __name__=='__main__':verify('--pilot' in sys.argv)
