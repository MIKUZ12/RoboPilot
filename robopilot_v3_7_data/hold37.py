"""End the published command independently from the physical support and native actions."""
from build37 import (ROOT37,MAN,REPORT,STATE,arms,cfg,record,curve,mask_index,sequence,
                     write,load,save,classify,pa,pq,pd,np,ProcessPoolExecutor)
from intent import extend
from dataset37 import read,key,inputs
import sys,shutil
LIMIT=cfg['support_rest']
PRE=STATE/'pre_hold'
PEN='fill_pen_holder__episode_0000000'

def shorten(row,ep):
 uid=row['episode_uid'];n=ep['episode_length']
 sc,seq=read(*key(row));data=record(uid);logs=[]
 masks=mask_index(uid,n,sequence(uid))
 for k,arr in sc.grasp.items():
  if '_fg_' in k:
   ef,t=k.split('_fg_');masks.setdefault(ef,np.zeros(n,bool))[int(t)]=bool(arr.size)
 def lifetime(arm,fields,info):
  # Preserve physical unit/contact metadata and both arms' real future events.
  # Cut only the repeated, already reached goal. Never cut inside an active path.
  ids=fields['plan_id'];goal=fields['goal'];end=fields['until']
  cut=(ids>0)&(end-goal>LIMIT)
  fields['hold_cut']=cut.copy()
  track=data[arm];g=track[2]
  ordered=sorted((s for s in seq if s['arm']==arm),key=lambda s:s['lo'])
  nxt={s['id']:b for s,b in zip(ordered,ordered[1:])}
  for pid in np.unique(ids[cut]):
   ix=np.flatnonzero(ids==pid);k=ix[0];h=int(goal[k]);stop=int(end[k]);exit_at=h+LIMIT
   seg=seq[pid-1]
   if fields['segments'][k]==2:seg=seq[seg['next_id']-1]
   assert seg['hi']==h and seg['arm']==arm and h<exit_at<stop
   assert (info['role'][h:stop]=='hold').all()
   # Track a stationary grip for audit even when a drifting visual centre
   # ended its former hold. This does not extend the plan or change intent risk.
   reach=extend(dict(seg,kind='EEF'),nxt.get(seg['id']),track,n,sc.pm)
   reach=min(reach,nxt.get(seg['id'],{'lo':n})['lo'])
   if g[h]<cfg['grip_band']:
    open_at=np.flatnonzero(g[h:reach]>=cfg['grip_band'])
    if len(open_at):reach=h+int(open_at[0])
   else:reach=h
   logs.append(dict(uid=uid,task=row['task_name'],arm=arm,plan=int(pid),kind=seg['kind'],
                    issue=int(fields['issue'][k]),goal=h,old_until=stop,until=exit_at,grip_until=reach))
   info['reason'][exit_at:stop]='retired_hold'
   info['role'][exit_at:stop]='stationary_hold'
   if reach>exit_at:
    assert not ((ids[exit_at:reach]!=0)&(ids[exit_at:reach]!=pid)).any()
    info['role'][exit_at:reach]='static_support'
    info['reason'][exit_at:reach]='retired_hold'
   end[ix]=exit_at
   for name,x in fields.items():x[exit_at:stop]='NONE' if name=='entity' else 0
 belt=load(ep['annotation_path']) if row['task_name']=='match_and_pick_from_conveyor' else None
 w,m=classify(uid,row['task_name'],n,data,seq,sc.pm,masks,belt,curve,lifetime=lifetime)
 return w,m,logs

def pilot():
 root=PRE if (PRE/'windows.parquet').exists() else MAN
 f=[('episode_uid','=',PEN)]
 old=pq.read_table(root/'windows.parquet',filters=f).to_pandas()
 ep=pq.read_table(MAN/'episodes.parquet',filters=f).to_pylist()[0]
 w,m,logs=shorten(old.iloc[0].to_dict(),ep);print(logs)
 new=w.to_pandas()
 for c in ['physical','reviewed','refined']:new[c]=old[c]
 assert np.array_equal(old.right_plan_id,new.right_plan_id)
 assert new.left_plan_id[115:135].eq(2).all() and new.left_plan_id[135:836].eq(0).all() and new.left_plan_id[836]==3
 assert m['left_role'][135:836].to_pylist()==['static_support']*701
 for t in [104,115,118,119,134,135,215,295,296,410,835,836]:
  r=new.iloc[t].to_dict();x=inputs(r)
  if 135<=t<836:assert not x['plan_present'][0] and not x['future_gpm_valid'][:,0].any()
  if 104<=t<135:
   for i,anchor in enumerate(cfg['anchors']):
    assert x['future_gpm_valid'][i,0].any()==(t+anchor<135)
  print(t,r['left_plan_id'],m['left_role'][t].as_py(),x['future_gpm_valid'][:,0].any((1,2,3)),r['right_plan_id'])
if __name__=='__main__' and '--pilot' in sys.argv:pilot()

def revise_episode(arg):
 row,ep=arg
 w,m,logs=shorten(row,ep)
 return row['episode_uid'],w,m,logs

def apply(fresh=False):
 PRE.mkdir(exist_ok=True)
 for f in ('windows.parquet','sampling_metadata.parquet','segments.csv','episodes.csv'):
  src=(REPORT if f.endswith('.csv') else MAN)/f
  if fresh or not (PRE/f).exists():
   tmp=PRE/(f+'.tmp');shutil.copy2(src,tmp);tmp.replace(PRE/f)
 w0,m0=[pq.read_table(PRE/(name+'.parquet')) for name in ('windows','sampling_metadata')]
 assert 'left_hold_cut' not in w0.column_names
 uids=w0['episode_uid'].to_numpy()
 edges=np.r_[0,np.flatnonzero(uids[1:]!=uids[:-1])+1,len(uids)]
 bounds={uids[i]:(int(i),int(j-i)) for i,j in zip(edges,edges[1:])}
 ep={s['episode_uid']:s for s in pq.read_table(MAN/'episodes.parquet',columns=['episode_uid','episode_length','annotation_path']).to_pylist()}
 # Include plans suppressed by conflict so the candidate metadata also expires.
 affected=set()
 for arm in arms:
  k=arm+'_';ids=m0[k+'candidate_id'].to_numpy();held=m0[k+'reason'].to_numpy()=='held'
  groups=np.r_[0,np.flatnonzero((uids[1:]!=uids[:-1])|(ids[1:]!=ids[:-1])|(held[1:]!=held[:-1]))+1,len(ids)]
  ix=groups[:-1];affected.update(uids[ix[held[ix]&(np.diff(groups)>LIMIT)]])
  affected.update(uids[w0[k+'until'].to_numpy()-w0[k+'goal'].to_numpy()>LIMIT])
  w0=w0.append_column(k+'hold_cut',pa.array(np.zeros(len(w0),bool)))
 jobs=[(w0.slice(bounds[uid][0],1).to_pylist()[0],ep[uid]) for uid in sorted(affected)]
 changes={};events=[]
 with ProcessPoolExecutor(2) as pool:
  for uid,w,m,logs in pool.map(revise_episode,jobs,chunksize=5):
   if logs:changes[uid]=(w,m);events.extend(logs)
 print('episodes',len(changes),'candidate plans',len(events),flush=True)
 tables=[]
 for index,src in enumerate((w0,m0)):
  parts=[]
  for uid,(start,length) in bounds.items():
   chunk=src.slice(start,length)
   if uid in changes:
    part=changes[uid][index]
    for c in ('physical','reviewed','refined'):
     if c in chunk.column_names:part=part.append_column(c,chunk[c])
    chunk=part.select(src.column_names)
   parts.append(chunk)
  out=pa.concat_tables(parts).combine_chunks()
  assert all(out[k].equals(src[k]) for k in ('episode_uid','t'))
  tables.append(out)
 w,m=tables
 old=w0.to_pandas();new=w.to_pandas()
 assert w['quality'].equals(m['quality'])
 st=pd.DataFrame({'windows':np.ones(len(old),dtype=int)})
 before=old.quality.isin(['Core','Transition']);after=new.quality.isin(['Core','Transition'])
 st['old_guided']=before;st['final_guided']=after
 assert not (after&~before).any()
 retired=np.zeros(len(new),bool);was_obj=retired.copy();is_obj=retired.copy()
 for arm in arms:
  k=arm+'_';a=old[k+'plan_id']>0;b=new[k+'plan_id']>0
  expected=a&(old.t>=old[k+'goal']+LIMIT)
  assert np.array_equal(a&~expected,b),arm
  assert not ((new[k+'until']-new[k+'goal'])>LIMIT).any()
  assert not (b&(new.t>=new[k+'until'])).any()
  assert np.array_equal(new[k+'until'][b],np.minimum(old[k+'until'],old[k+'goal']+LIMIT)[b])
  for col in ('plan_id','issue','segments','reference_present','goal','entity'):
   assert old.loc[~expected,k+col].equals(new.loc[~expected,k+col]),(k,col)
  assert not new.loc[expected,k+'reference_present'].any()
  st[k+'retired']=expected
  retired|=expected
  was_obj|=(old[k+'entity']=='OBJECT')|(old[k+'segments']==2)
  is_obj|=(new[k+'entity']=='OBJECT')|(new[k+'segments']==2)
 st['retired_either']=retired;st['other_arm_kept']=retired&after
 st['lost_guidance']=before&~after;st['object_before']=was_obj;st['object_after']=is_obj
 assert np.array_equal(after,(new.left_plan_id>0)|(new.right_plan_id>0))
 # A blocked candidate may retire without ever being present in the input.
 # In particular, the row then changes from Conflict to NoGuidance.
 candidate_retired=np.zeros(len(new),bool)
 for a in arms:
  k=a+'_candidate_id'
  left=m0[k].to_numpy();right=m[k].to_numpy()
  removed=left!=right
  assert np.all((left[removed]>0)&(right[removed]==0))
  assert np.all(m0[a+'_reason'].to_numpy()[removed]=='held')
  candidate_retired|=removed
 assert not (retired&~candidate_retired).any()
 assert old.quality[~candidate_retired].equals(new.quality[~candidate_retired])
 st['reclassified_without_input_change']=(old.quality!=new.quality)&~retired
 print(pd.crosstab(old.quality[st.reclassified_without_input_change],new.quality[st.reclassified_without_input_change]))
 per=st.groupby(new.task_name).sum()
 per.to_csv(REPORT/'hold_by_task.csv')
 # Segment logs count issued windows for each centre, including paired approaches.
 changes_csv=pd.read_csv(PRE/'segments.csv')
 ev=pd.DataFrame(events)
 ev['removed']=0
 for arm in arms:
  k=arm+'_'
  drop=st[k+'retired']
  counts=old.loc[drop].groupby(['episode_uid',k+'plan_id']).size().to_dict()
  for idx,r in ev[ev.arm==arm].iterrows():ev.at[idx,'removed']=counts.get((r.uid,r.plan),0)
  for idx,s in changes_csv[changes_csv.arm==arm].iterrows():
   pid=s.id
   if s.paired and s.uid in changes:
    seq=read(*key(old.iloc[bounds[s.uid][0]].to_dict()))[1]
    pid=next(p['id'] for p in seq if p['next_id']==s.id)
   changes_csv.at[idx,'issued']-=counts.get((s.uid,pid),0)
 assert (changes_csv.issued>=changes_csv.moving).all()
 assert int(ev.removed.sum())==int(st.left_retired.sum()+st.right_retired.sum())
 episodes=pd.read_csv(PRE/'episodes.csv')
 episodes['issued']=episodes.uid.map(changes_csv.groupby('uid').issued.sum()).fillna(0).astype(int)
 changes_csv.to_csv(REPORT/'segments.csv',index=False)
 episodes.to_csv(REPORT/'episodes.csv',index=False)
 ev.to_csv(REPORT/'hold_intervals.csv',index=False)
 summary=dict(limit_frames=LIMIT,episodes=len(changes),tasks=len(ev.task.unique()),plans=len(ev),
              plans_with_removed_windows=int((ev.removed>0).sum()),totals=per.sum().to_dict(),
              quality=new.quality.value_counts().to_dict())
 save(REPORT/'hold_summary.json',summary)
 print(summary,flush=True)
 write(MAN,'windows',w);write(MAN,'sampling_metadata',m)
 from reference37 import apply as expire_references
 expire_references(fresh=True)

if __name__=='__main__' and '--pilot' not in sys.argv:apply()
