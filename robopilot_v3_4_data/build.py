from unified import *
import pyarrow as pa,pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
policy=cfg['sampling']
def one(item):
 u,task,n,old,prior,conservative=item
 n=int(n);sc=Plans(u);assert n==sc.n
 t=np.arange(n-1);f=t[:,None]+np.arange(1,33);real=f<n;f=np.minimum(n-1,f);den=real.sum(1)
 win=dict(episode_uid=[u]*len(t),task_name=[task]*len(t),t=t.astype('i'))
 meta=dict(episode_uid=[u]*len(t),t=t.astype('i'),legacy_guided=old,priority_candidate=prior,conservative_candidate=conservative,real_actions=den)
 anynew=np.zeros_like(real);unknown=anynew.copy();critical=np.zeros(len(t),bool);contact=critical.copy();uncertain=critical.copy();has=critical.copy();unexplained=critical.copy();confidence=np.ones(len(t),'f')
 anchor_ok=np.zeros((n-1,2,8),bool)
 with np.load(A/u/'eef_tracks.npz') as z:
  for i,a in enumerate(arms):
   prefix=a+'_';g=z[prefix+'gripper'];xyz=z[prefix+'tcp_3d'];pv=z[prefix+'projection_valid']
   ds=norm(np.diff(xyz,axis=0,prepend=xyz[:1]));cum=np.cumsum(ds)
   event=np.abs(np.diff(g,prepend=g[0]))>.10
   active=(ds>.001)|(g<.86)
   ids=np.zeros(n,int);names=[None];types=np.full(n,'C');source=np.full(n,'none',dtype='U10')
   phase_now=np.where(active,'Unknown','Idle').astype('U12')
   start=np.zeros(n,bool);unc=start.copy();ref=start.copy();conf=np.zeros(n,'f')
   exists=np.zeros((n,3),bool)
   for j,x in enumerate(sc.schedule[a],1):
    pid=x['plan_id'];names.append(pid)
    l,s,b,h,v=[x[k] for k in ('issue','start','end','post_end','until')];sl=slice(l,v+1)
    assert not ids[sl].any() and x['type'] in 'AB' and any(x['path_present'])
    ids[sl]=j;types[sl]=x['type'];source[sl]=x['source'];ref[sl]=x['reference_present']
    exists[sl]=x['path_present'];conf[sl]=x['confidence'];unc[sl]=x['boundary_uncertain']
    start[s]=True;phase_now[l:s]='Pre';phase_now[s:b+1]='Interaction';phase_now[b+1:h+1]='Post';phase_now[h+1:v+1]='Completed'
    for zidx,step in enumerate(cfg['anchors']):
     tt=np.arange(l,min(v+1,n-step));future=tt+step
     anchor_ok[tt,zidx,i*4:i*4+3]=x['path_present']
     anchor_ok[tt,zidx,i*4+3]=pv[future]
     if x['type']=='A':
      valid=sc.pm[pid+'_object_valid'];origin=int(sc.pm[pid+'_object_start'])
      inside=(future>=origin)&(future<origin+len(valid))&(future<=h)
      anchor_ok[tt[inside],zidx,i*4+1]=valid[future[inside]-origin]
      inter=(future>=s)&(future<=b)
      assert np.all(inside[inter])
      anchor_ok[tt[inter],zidx,i*4+3]=valid[future[inter]-origin]
   cur=ids[t];issued=cur>0;has|=issued;other=ids[f]!=cur[:,None]
   new=real&other&(ids[f]>0);anynew|=new
   missing=real&(phase_now[f]=='Unknown');unknown|=missing
   tail=real&issued[:,None]&~new&((phase_now[f]=='Completed')|(phase_now[f]=='Idle'))
   critical|=((new|missing)&event[f]).any(1);contact|=(new&start[f]).any(1)
   uncertain|=unc[t];confidence=np.minimum(confidence,np.where(issued,conf[t],1))
   excursion=norm(xyz[f]-xyz[t,None]).max(1)
   unplanned=~issued&((cum[f[:,-1]]-cum[t]>policy['low_motion_length_m'])|(excursion>policy['low_motion_range_m'])|(np.abs(g[f]-g[t,None]).max(1)>.1))
   # After a valid plan expires, the same arm can also execute unprovided motion.
   # Measure only steps outside all plans, excluding displacement caused by the issued plan.
   uncovered=real&(ids[f]==0)
   movement=np.cumsum((xyz[f]-xyz[f-1])*uncovered[:,:,None],axis=1)
   grip_change=np.cumsum((g[f]-g[f-1])*uncovered,axis=1)
   after=issued&(((ds[f]*uncovered).sum(1)>policy['low_motion_length_m'])|(norm(movement).max(1)>policy['low_motion_range_m'])|(np.abs(grip_change).max(1)>.10))
   meta[prefix+'unprovided_after_plan']=after
   unplanned|=after
   unexplained|=unplanned
   win[prefix+'plan_id']=pa.array(np.array(names,object)[cur].tolist(),type=pa.string())
   win[prefix+'type']=types[t];win[prefix+'reference_present']=ref[t];win[prefix+'plan_present']=issued
   win[prefix+'path_present']=pa.FixedSizeListArray.from_arrays(pa.array(exists[t].ravel()),3)
   meta[prefix+'phase']=phase_now[t];meta[prefix+'source']=source[t];meta[prefix+'confidence']=conf[t]
   meta[prefix+'unknown_ratio']=missing.sum(1)/den;meta[prefix+'new_intent_ratio']=new.sum(1)/den;meta[prefix+'natural_tail_ratio']=tail.sum(1)/den
   meta[prefix+'unprovided_motion']=unplanned
   for step in cfg['anchors']:
    target=t+step;lab=phase_now[np.minimum(target,n-1)].copy()
    lab[(ids[np.minimum(target,n-1)]!=cur)&issued]='Completed';lab[~issued]='Unknown';lab[target>=n]='Padding'
    meta[prefix+'phase_'+str(step)]=lab
 ratio=anynew.sum(1)/den;unk=unknown.sum(1)/den
 # A lack of a second track alone never removes a valid first hand.
 severe=(ratio>policy['max_new'])|contact|critical|(unexplained&(unk>.5))|(confidence<.45)
 trans=(ratio>0)|uncertain|unexplained|(unk>0)|(confidence<.7)
 quality=np.select([~has|severe,trans],['Replay','Transition'],default='Core')
 win['quality']=quality
 meta.update(joint_new_intent_ratio=ratio,unresolved_ratio=unk,boundary_uncertain=uncertain,new_object_contact=contact,unprovided_gripper_event=critical,confidence=np.where(has,confidence,0.),reason=np.select([~has,contact,critical,ratio>policy['max_new'],unexplained&(unk>.5),confidence<.45,trans],['no_plan','new_contact','critical_event','new_intent','unprovided_motion','weak_evidence','transition'],default='core'))
 for j,step in enumerate(cfg['anchors']):
  meta[f'gpm_valid_{step}']=pa.FixedSizeListArray.from_arrays(pa.array(anchor_ok[:,j].ravel()),8)
 return pa.table(win),pa.table(meta)
def main():
 src=pd.read_parquet(M/'windows.parquet',columns=['episode_uid','task_name','t','bucket'])
 p=pd.read_parquet(REC/'priority.parquet',columns=['episode_uid','t'])
 c=pd.read_parquet(REC/'base_candidates.parquet',columns=['uid','t','clean'])
 c=c.loc[c.clean].rename(columns={'uid':'episode_uid'})
 idx=['episode_uid','t']
 assert not src.duplicated(idx).any() and not p.duplicated(idx).any()
 src['prior']=src.set_index(idx).index.isin(p.set_index(idx).index)
 src['conservative']=src.set_index(idx).index.isin(c.set_index(idx).index)
 assert src.prior.sum()==len(p) and src.conservative.sum()==len(c)
 jobs=[]
 for uid,v in src.groupby('episode_uid',sort=False):
  assert np.array_equal(v.t,np.arange(len(v)))
  jobs.append((uid,v.task_name.iloc[0],len(v)+1,(v.bucket!='Base-replay').to_numpy(),v.prior.to_numpy(),v.conservative.to_numpy()))
 targets=[MAN/'windows.parquet',MAN/'sampling_metadata.parquet'];tmp=[p.with_suffix('.tmp') for p in targets];writers=[]
 import contextlib
 with contextlib.ExitStack() as stack, ProcessPoolExecutor(16) as pool:
  outputs=[]
  for k,result in enumerate(pool.map(one,jobs,chunksize=3)):
   if not writers:
    writers=[stack.enter_context(pq.ParquetWriter(p,t.schema,compression='zstd')) for p,t in zip(tmp,result)]
   outputs.append(result)
   if len(outputs)==25 or k+1==len(jobs):
    for w,parts in zip(writers,zip(*outputs)):w.write_table(pa.concat_tables(parts))
    outputs=[]
 for p,q in zip(tmp,targets):
  assert pq.ParquetFile(p).metadata.num_rows==len(src)
  p.replace(q)
 print(len(src),len(jobs),int(src.prior.sum()),len(c))
if __name__=='__main__':main()
