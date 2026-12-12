import argparse,os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import pyarrow as pa,pyarrow.parquet as pq
from entities import *
from common import writepq

Q=CFG['quality']
def process(job):
    uid,task,n,old_quality,old_none,refresh=job
    d=OUT/uid
    updated=(d/'early.json').is_file() and (d/'windows.parquet').is_file() and (d/'windows.parquet').stat().st_mtime<(d/'early.json').stat().st_mtime and any(r['reason']=='accepted' for r in load(d/'early.json'))
    if refresh or updated or not (d/'windows.parquet').exists():
        static,plans,excluded=construct(uid)
    else:
        static=load(d/'conditions.json');plans=load(d/'schedule.json')
        return uid,flatten(uid,task,static,plans)
    sc=Sequence(uid)
    assert n==sc.n
    t=np.arange(n-1,dtype=np.int32)
    f=t[:,None]+np.arange(1,33)
    real=f<n;f=np.minimum(n-1,f);den=real.sum(1)
    win=dict(episode_uid=[uid]*len(t),task_name=[task]*len(t),t=t)
    meta=dict(episode_uid=[uid]*len(t),t=t,v34_quality=old_quality,v34_no_plan=old_none,real_actions=den)
    anyplan=np.zeros(len(t),bool);risk=anyplan.copy();unc=anyplan.copy()
    events=anyplan.copy();critical=anyplan.copy();unknown=np.zeros_like(real);new=unknown.copy()
    conf=np.ones(len(t),'f');motion=anyplan.copy()
    with np.load(A/uid/'eef_tracks.npz') as z:
        for ai,a in enumerate(arms):
            pre=a+'_';xyz=z[pre+'tcp_3d'];g=z[pre+'gripper'];pv=sc.pv[a]
            step=norm(np.diff(xyz,axis=0,prepend=xyz[:1]))
            dg=np.abs(np.diff(g,prepend=g[0]))
            high=(step>M['step_m'])|(dg>.10)
            ids=np.zeros(n,int);index=np.full(n,-1,int)
            entity=np.full(n,'NONE',dtype='U10')
            name=[None];lens=[0];types=['NONE'];refs=[False];newmotion=np.zeros(n,bool)
            occluded=np.zeros(n,bool);last_slot=np.zeros(n,bool);begins=np.zeros(n,bool)
            for pid,p in plans.items():
                if p['arm']!=a:continue
                l,h,v=p['issue'],p['finish'],p['until'];sl=slice(l,v+1)
                assert not ids[sl].any() and 0<=l<=h<=v<n
                seq=static[pid]['segments'];assert len(seq)==len(p['times'])
                ids[sl]=len(name);name.append(pid);lens.append(len(seq))
                kinds=set(s['entity'] for s in seq)
                types.append('MIXED' if len(kinds)>1 else next(iter(kinds)))
                refs.append(any(s['reference'] for s in seq))
                conf[l:min(v+1,n-1)]=np.minimum(conf[l:min(v+1,n-1)],p['confidence'])
                unc[l:v+1]|=p['uncertain']
                entity[h+1:v+1]='COMPLETED'
                cursor=l
                for k,(s,b) in enumerate(zip(seq,p['times'])):
                    x,y=b['lo'],b['hi'];assert cursor==x;cursor=y+1
                    index[x:y+1]=k;entity[x:y+1]=s['entity']
                    newmotion[x:y+1]=b['source'] in ['free_motion','gripped_motion']
                    if k==len(seq)-1:last_slot[x:y+1]=True
                    if s['entity']=='OBJECT':
                        begins[x]=True;prefix=b['sid']+'_curve_'
                        offset=int(sc.pm[prefix+'start']);occluded[x:y+1]=~sc.pm[prefix+'valid'][x-offset:y+1-offset].astype(bool)
                assert cursor==h+1
            cur=ids[t];issued=cur>0;anyplan|=issued
            unseen=real&(ids[f]>0)&(ids[f]!=cur[:,None])
            no=real&(ids[f]==0);unk=no&high[f];unknown|=unk;new|=unseen
            outside=unseen|no
            critical|=(unseen&begins[f]).any(1);events|=(outside&(dg[f]>.10)).any(1)
            # Count real, unexplained movement independently of assigned plan type.
            delta=np.cumsum((xyz[f]-xyz[f-1])*no[:,:,None],axis=1)
            moved=((step[f]*no).sum(1)>.02)|(norm(delta).max(1)>.01)
            motion|=moved
            win[pre+'plan_id']=pa.array(np.asarray(name,object)[cur].tolist(),type=pa.string())
            win[pre+'segments']=np.asarray(lens,dtype='i')[cur]
            win[pre+'plan_type']=np.asarray(types)[cur];win[pre+'reference_present']=np.asarray(refs)[cur]
            meta[pre+'entity']=entity[t];meta[pre+'segment_index']=index[t]
            meta[pre+'recovered_motion']=newmotion[t];meta[pre+'unprovided_motion']=moved
            meta[pre+'new_intent_ratio']=unseen.sum(1)/den;meta[pre+'unknown_ratio']=unk.sum(1)/den
            meta[pre+'compatible_tail_ratio']=(real&issued[:,None]&~unseen&((entity[f]=='COMPLETED')|(no&~high[f]))).sum(1)/den
            meta[pre+'within_plan_switch']=(real&issued[:,None]&(ids[f]==cur[:,None])&(index[f]!=index[t,None])&(index[f]>=0)).any(1)
            for h in H:
                future=t+h;ok=issued&(future<n);fi=np.minimum(future,n-1)
                same=ids[fi]==cur;live=ok&same&(index[fi]>=0)
                is_obj=live&(entity[fi]=='OBJECT')
                tag=np.where(live,entity[fi],np.where(ok,'COMPLETED',np.where(issued,'PADDING','NONE')))
                # Valid zero for completed paths. Unknown object only masks its own slot.
                paths=ok&(~(live&occluded[fi])|(np.asarray(lens)[cur]>1))
                meta[pre+'entity_'+str(h)]=tag
                meta[pre+'active_valid_'+str(h)]=ok&np.where(is_obj,~occluded[fi],pv[fi])
                meta[pre+'path_valid_'+str(h)]=paths
                meta[pre+'remaining_'+str(h)]=live&(~occluded[fi]|~last_slot[fi])
    ratio=new.sum(1)/den;unk=unknown.sum(1)/den
    risk=critical|events|(ratio>Q['unprovided_ratio'])|(motion&(unk>.5))|(conf<Q['min_confidence'])
    transition=unc|motion|(unk>0)|(ratio>0)|(conf<Q['core_confidence'])
    quality=np.select([~anyplan,risk,transition],['NoGuidance','Conflict','Transition'],default='Core')
    win['quality']=quality
    meta.update(quality=quality,confidence=np.where(anyplan,conf,0),boundary_uncertain=unc,
                new_object_contact=critical,unprovided_gripper_event=events,joint_new_intent_ratio=ratio,unknown_ratio=unk,
                reason=np.select([~anyplan,critical,events,ratio>Q['unprovided_ratio'],motion&(unk>.5),conf<Q['min_confidence'],transition],
                    ['no_plan','new_object','gripper_change','new_intent','unprovided_motion','weak_evidence','transition'],default='core'))
    writepq(d/'sampling.parquet',pa.table(meta));writepq(d/'windows.parquet',pa.table(win))
    return uid,flatten(uid,task,static,plans)

def flatten(uid,task,static,plans):
    ps=[];ss=[]
    for pid,p in plans.items():
        seq=static[pid]['segments']
        base=dict(episode_uid=uid,task_name=task,arm=p['arm'],plan_id=pid)
        ps.append(dict(**base,**{k:p[k] for k in ('issue','finish','until','confidence','uncertain')},
                       pattern='-'.join(s['entity'] for s in seq),n_segments=len(seq),n_objects=sum(s['entity']=='OBJECT' for s in seq)))
        for j,(s,b) in enumerate(zip(seq,p['times'])):
            ss.append(dict(**base,ordinal=j,entity=s['entity'],reference=s['reference'],points=len(s['path']),**b))
    return ps,ss

def run(pilot=False,refresh=False,workers=16):
    folder=HERE/'state'/'pilot' if pilot else INDEX
    folder.mkdir(exist_ok=True,parents=True)
    src=pd.read_parquet(OLD/'windows.parquet',columns=['episode_uid','task_name','t','left_type','right_type','quality'])
    jobs=[];seen=set()
    for uid,part in src.groupby('episode_uid',sort=False):
        task=part.task_name.iloc[0]
        if pilot and task in seen and uid not in ['fill_pen_holder__episode_0000015','insert_tubes__episode_0000087','fill_egg_holder__episode_0000030']:continue
        assert np.array_equal(part.t,np.arange(len(part)))
        seen.add(task);jobs.append((uid,task,len(part)+1,part.quality.to_numpy(),((part.left_type=='C')&(part.right_type=='C')).to_numpy(),refresh))
    ps=[];ss=[];num=0;print('pilot' if pilot else 'all',len(jobs),flush=True)
    files=['windows.parquet','sampling_metadata.parquet'];buffers=[[],[]];writers=[]
    with ExitStack() as stack,ProcessPoolExecutor(workers) as pool:
        for j,(uid,(plans,segments)) in enumerate(pool.map(process,jobs,chunksize=2)):
            ps.extend(plans);ss.extend(segments)
            tables=[pq.read_table(OUT/uid/s) for s in ('windows.parquet','sampling.parquet')]
            assert len(tables[0])==len(tables[1])==jobs[j][2]-1
            num+=len(tables[0])
            if not writers:
                writers=[stack.enter_context(pq.ParquetWriter(folder/(k+'.tmp'),table.schema,compression='zstd')) for k,table in zip(files,tables)]
            for b,table in zip(buffers,tables):b.append(table)
            if len(buffers[0])==25 or j==len(jobs)-1:
                for b,w in zip(buffers,writers):w.write_table(pa.concat_tables(b));b.clear()
    for name in files:(folder/(name+'.tmp')).replace(folder/name)
    writepq(folder/'plans.parquet',ps);writepq(folder/'segments.parquet',ss)
    if not pilot:
        assert num==len(src)
        for name in ['episodes.parquet','split_manifest.json','robodojo_normalization_stats.npy']:
            if not (INDEX/name).exists():(INDEX/name).symlink_to(os.path.relpath(OLD/name,INDEX))
    print('tasks windows plans segments',len(seen),num,len(ps),len(ss),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--refresh',action='store_true');ap.add_argument('--workers',type=int,default=16)
    run(**vars(ap.parse_args()))
