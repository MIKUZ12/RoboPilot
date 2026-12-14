"""Apply scoped V3.6 grasp and legacy track reviews on the physical snapshot."""
from types import SimpleNamespace
from copy import deepcopy
from physical_scan import *
from intent import classify
from general import parts
from v36_dataset import REVIEWED as B
DEST=B/'manifests'
OUT=B/'annotations'
REPORT=B/'reports'

def stable_interval(data,l,h):
 # As in physical_scan, remove finger ramps, never discard an actual movement.
 _,xyz,g,_=data
 moves=np.flatnonzero(motion(xyz[l:h+1]))+l
 if len(moves)<3:return
 a,b=int(moves[0]),int(moves[-1])+1
 for i,j in runs(g<cfg['grip_band']):
  if i and i<=a<b<=j and (np.abs(g[a:b+1]-np.median(g[i:j+1]))<=.05).all():
   return a,b

def large_support(r,sc,s,tcp):
 # Only a distance flag may be explained by a large foreground. Test both
 # the contact region and the old track against the same observed component.
 if not r.far or r.jump or r.low_visible or r.weak or r.co_steps<5 or not r.co_ratio>=.65:return 0
 x,ok=curve(sc.pm,s);x=(x+.5)*[2,1.875]-.5
 seen=0
 for t in np.linspace(r.lo,r.hi,5).round().astype(int):
  if not ok[t-r.lo]:continue
  m=sc.mask(r.ef,int(t))
  if m is None:continue
  _,cc=cv2.connectedComponents((m>0).astype('uint8'))
  def ids(p,rad):
   a,b=np.rint(p).astype(int);y,x=np.ogrid[-b:480-b,-a:640-a]
   return set(cc[x*x+y*y<=rad*rad])-{0}
  if ids(tcp[t],18)&ids(x[t-r.lo],10):seen+=1
 return seen

def fallback(s,track,case):
 # Reuse the standard V3.6 EEF split. Do not turn an unreliable long object
 # sequence into a single long EEF command spanning rests or reversals.
 xy,xyz,g,pv=track;l,h=s['lo'],s['hi']
 cuts=[q for a,b in runs(g<cfg['grip_band']) if b-a+1>=cfg['min_hold'] for q in (a,b+1) if l<q<h]
 rests=[]
 for a,b in runs(~motion(xyz[l:h+1])):
  if b-a+1>=cfg['rest']:
   edges=[l+a]+[q for q in cuts if l+a<q<l+b+1]+[l+b+1]
   rests.extend(zip(edges,edges[1:]))
 out=[]
 for a,b in parts(xy[l:h+1],pv[l:h+1],l,h,cuts,rests,True):
  seg=dict(s,id='edge_'+case+'_'+str(a),kind='EEF',role='gripped_motion' if g[a]<cfg['grip_band'] else 'free_motion',
           reference='',ref_start=-1,source='review_fallback',sid='review_'+case,lo=a,hi=b,
           uncertain=True,confidence=min(.8,s['confidence']))
  if not out:seg['original_contact']=l
  out.append(seg)
 if not out:
  # A stationary support must keep its risk boundary, with no invented motion.
  out=[dict(s,kind='EEF',role='hold',reference='',ref_start=-1,source='review_fallback',sid='review_'+case,
            original_contact=l,uncertain=True,confidence=0.)]
 return out

def review(arg):
 ep,physical,rows=arg
 uid,task,n=map(ep.get,['episode_uid','task_name','episode_length'])
 d=A/uid;raw=record(uid);seq=deepcopy(spec(uid,physical));original=list(seq)
 sc=CleanSide(uid,physical)
 assocs=load(d/'arm_object_associations.json');frames={};j=load(ep['annotation_path'])
 patch={};logs=[];changed=False
 with h5py.File(ep['episode_path']) as f,np.load(d/'eef_tracks.npz') as z,np.load(d/'object_tracks.npz') as tr:
  for r in rows:
   arm=r.arm;l,h=r.lo,r.hi;legacy=r.batch=='track'
   ef=r.ef if legacy else r.effect
   log=dict(uid=uid,task=task,arm=arm,batch=r.batch,lo=l,hi=h,effect=ef,
            status='unchanged',reason='',case=r.image.split('/')[-1].split('.')[0])
   logs.append(log)
   group=sorted([s for s in seq if s['arm']==arm and s['lo']<h and s['hi']>l],key=lambda s:s['lo'])
   log['previous_ids']='/'.join(str(s['id']) for s in group)
   if legacy:
    first=original[r.pid-1];s=original[first['next_id']-1] if first['kind']=='EEF' else first
    assert group==[s] and (s['lo'],s['hi'],s['reference'],s['source'])==(l,h,ef,'v33')
    log['flags']='/'.join(k for k in ('low_visible','jump','weak','far') if getattr(r,k))
    log['support_frames']=large_support(r,sc,s,z[arm+'_tcp_2d'])
    if log['support_frames']==5:
     log['reason']='large_connected_foreground';continue
   else:
    if len({s['unit'] for s in group})!=1 or any(x['hi']!=y['lo'] for x,y in zip(group,group[1:])):
     log['reason']='distinct_units_or_gap';continue
    if any(s['role'] not in ('carry','gripped_motion') and s['source']!='verified_track' for s in group) or any(s['next_id'] or any(v['next_id']==s['id'] for v in seq) for s in group):
     log['reason']='paired_or_incompatible';continue
    assert all(s['reference'] in ('',ef) for s in group)
   a,b=l,h
   if not legacy:
    # A pre-existing OBJECT starting earlier must be preserved in full.
    if group[0]['kind']=='OBJECT':a=min(l,group[0]['lo'])
    if group[-1]['kind']=='OBJECT':b=max(h,group[-1]['hi'])
   def solve(a,b,info):
    if task not in TASKS:return 'outside_rigid_scope'
    items=[dict(arm=arm,lo=a,hi=b,reference=ef if legacy else '')]
    assoc=get_effect(assocs,arm,a,b,items)
    if not assoc or assoc['effect_id']!=ef:return 'no_matching_instance'
    if any(s['arm']!=arm and s['kind']=='OBJECT' and s['reference']==ef and s['lo']<b and s['hi']>a for s in seq):return 'shared_effect'
    return attempt(ep,items,assoc,raw,z,tr,f,j,frames,info)
   ans=solve(a,b,log)
   if legacy and isinstance(ans,str):
    sub=stable_interval(raw[arm],l,h)
    if sub and sub!=(l,h):
     trial={};other=solve(*sub,trial)
     if isinstance(other,str):log['trim_rejection']=other
     else:
      log['full_rejection']=ans;log.update(trial);a,b=sub;ans=other
   if isinstance(ans,str):
    log['reason']=ans
    if not legacy:continue
    # Remove unsupported paired object and its reference. schedule() applies
    # real EEF geometry, minimum extent, and the usual conflict filters.
    s=group[0]
    for q in seq:
     if q['next_id']==s['id']:q.update(next_id=0,reference='',ref_start=-1)
    i=seq.index(s);pieces=fallback(s,raw[arm],log['case'])
    seq[i:i+1]=pieces
    log.update(status='eef_fallback',new_sid=pieces[0]['sid'],start=l,end=h);changed=True
    continue
   dense,valid,hits=ans
   assert hits[0] is not None
   sid='review_'+log['case'];key=sid+'_curve_'
   patch[key+'start']=np.int32(a);patch[key+'dense']=dense;patch[key+'valid']=valid
   for i,hit in enumerate(hits):
    k=ef+'_fg_'+str(a+i)
    assert k not in patch
    patch[k]=np.stack(hit[1:]).astype('uint16') if hit is not None else np.empty((2,0),'uint16')
   new=dict(group[0],sid=sid,kind='OBJECT',role='object',source=log['proxy'],reference=ef,
            ref_start=a,lo=a,hi=b,uncertain=True,confidence=min(.8,min(v['confidence'] for v in group)))
   # A paired approach may not use an instance first confirmed after issue.
   for q in seq:
    if q['next_id']==new['id']:q.update(next_id=0,reference='',ref_start=-1)
   replacements=[new]
   for old,i,k in [(group[0],group[0]['lo'],a),(group[-1],b,group[-1]['hi'])]:
    if i>=k:continue
    # Keep genuine outer EEF movement. A stationary finger ramp does not
    # create another instruction or a projected object after release.
    if not motion(raw[arm][1][i:k+1]).any():continue
    assert old['kind']=='EEF'
    frag=dict(old,id=-3*len(logs)-len(replacements),lo=i,hi=k,sid=sid+'_edge_'+str(i))
    replacements.append(frag)
   if legacy:new["original_contact"]=l
   idx=seq.index(group[0])
   seq=[v for v in seq if v not in group]
   seq[idx:idx]=sorted(replacements,key=lambda s:s['lo'])
   log.update(status='proxy',reason='verified',new_sid=sid,start=a,end=b);changed=True
 if not changed:return uid,None,logs
 remap={s['id']:i for i,s in enumerate(seq,1)}
 assert len(remap)==len(seq)
 for s in seq:
  s['id']=remap[s['id']]
  if s['next_id']:s['next_id']=remap[s['next_id']]
 masks=mask_index(uid,n,sequence(uid))
 for k,arr in {**sc.grasp,**patch}.items():
  if '_fg_' in k:
   ef,t=k.split('_fg_');masks.setdefault(ef,np.zeros(n,bool))[int(t)]=bool(arr.size)
 w,m=classify(uid,task,n,raw,seq,ChainMap(patch,sc.pm),masks,None,curve)
 for log in logs:
  if 'new_sid' not in log:continue
  ids=[s['id'] for s in seq if s['sid']==log['new_sid'] and s['arm']==log['arm']]
  assert ids
  keep=np.isin(w[log['arm']+'_plan_id'].to_numpy(),ids)
  log.update(new_ids='/'.join(map(str,ids)),issued=int(keep.sum()),in_motion_interval=int(keep[log['start']:log['end']].sum()))
 tmp=OUT/(uid+'.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**patch)
 tmp.replace(OUT/(uid+'.npz'))
 save(OUT/(uid+'.json'),dict(segments=seq,decisions=logs))
 return uid,(w,m,[dict(episode_uid=uid,task_name=task,**s) for s in seq]),logs

def jobs_for_review():
 eps={s['episode_uid']:s for s in pq.read_table(F/'episodes.parquet').to_pylist()}
 rows=defaultdict(list)
 for batch in ['candidate','track']:
  df=pd.read_csv(D/(batch+'_review.csv')).assign(batch=batch)
  for r in df.to_dict("records"):rows[r["uid"]].append(SimpleNamespace(**r))
 w=pq.read_table(F/'windows.parquet',columns=['episode_uid','physical']).to_pandas()
 live=set(w.loc[w.physical,'episode_uid'])
 return [(eps[k],k in live,v) for k,v in rows.items()]

def build_review():
 for d in (OUT,REPORT,DEST):d.mkdir(exist_ok=True,parents=True)
 jobs=jobs_for_review();changes={};logs=[]
 with ProcessPoolExecutor(2) as pool:
  for uid,res,decisions in pool.map(review,jobs):
   if res:changes[uid]=res
   logs.extend(decisions)
 df=pd.DataFrame(logs)
 print(df.groupby(['batch','status','reason']).size(),flush=True)
 for i,key in enumerate(('windows','sampling_metadata','segments')):
  old=pq.read_table(F/(key+'.parquet'))
  uids=old['episode_uid'].to_numpy()
  bounds=np.r_[0,np.flatnonzero(uids[1:]!=uids[:-1])+1,len(uids)]
  parts=[]
  for l,h in zip(bounds[:-1],bounds[1:]):
   uid=uids[l];t=old.slice(int(l),int(h-l))
   if uid in changes:
    replacement=changes[uid][i]
    if i==2:t=pa.Table.from_pylist(replacement,schema=old.schema)
    else:
     if i==0:replacement=replacement.append_column('physical',t['physical'])
     t=replacement.select(old.column_names)
   if i==0:t=t.append_column('reviewed',pa.array(np.full(len(t),uid in changes)))
   parts.append(t)
  table=pa.concat_tables(parts)
  if i<2:assert all(table[k].equals(old[k]) for k in ['episode_uid','t'])
  write(DEST,key,table)
 for name in ('episodes.parquet','split_manifest.json','robodojo_normalization_stats.npy'):
  if not (DEST/name).exists():(DEST/name).symlink_to('../../manifests/'+name)
 df.to_csv(REPORT/'decisions.csv',index=False)
 print(len(changes),'episodes updated')
if __name__=='__main__':build_review()
