"""Retry current proxy tests on independently detected closed-and-moving intervals. No label writes."""
from physical_scan import *
def retry(arg):
 task,rows=arg;out=[]
 eps={ep['episode_uid']:ep for ep in episodes([task])}
 for uid,group in rows.groupby('uid'):
  ep=eps[uid];d=A/uid;assocs=load(d/'arm_object_associations.json');raw=record(uid)
  j=load(ep['annotation_path']);frames={}
  with h5py.File(ep['episode_path']) as f,np.load(d/'eef_tracks.npz') as z,np.load(d/'object_tracks.npz') as tr:
   for r in group.itertuples():
    items=[dict(lo=r.lo,hi=r.hi,arm=r.arm,reference='')]
    log=dict(index=r.Index,reason='no_unique_instance')
    out.append(log)
    assoc=get_effect(assocs,r.arm,r.lo,r.hi,items)
    if not assoc:continue
    other='left' if r.arm=='right' else 'right'
    ef=assoc['effect_id'];log['effect']=ef
    if any(s['reference']==ef and s['arm']==other and s['lo']<r.hi and s['hi']>r.lo and s['kind']=='OBJECT' for s in sequence(uid)):
     log['reason']='shared_effect';continue
    test=attempt(ep,items,assoc,raw,z,tr,f,j,frames,log)
    log['reason']=test if isinstance(test,str) else 'passed'
 return out
if __name__=='__main__':
 df=pd.read_csv(D/'transport.csv')
 args=list(df[df.physical_scope & df.eef.gt(0)].groupby('task'))
 with ProcessPoolExecutor(2) as pool:
  retried=pd.DataFrame([s for batch in pool.map(retry,args) for s in batch]).set_index('index')
 z=df.join(retried)
 print(z.reason.value_counts())
 z.to_csv(D/'recheck.csv',index=False)
 z[z.reason.notna()].groupby(['task','reason']).agg(intervals=('uid','size'),eef_steps=('eef','sum')).reset_index().to_csv(D/'fallbacks.csv',index=False)
