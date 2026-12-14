"""Distance and motion diagnostics for inherited, issued green curves. No relabeling."""
from physical_scan import *
def run(arg):
 task,rows=arg
 checks=[]
 for uid,grp in rows.groupby('uid'):
  physical=(P/'annotations'/(uid+'.json')).exists()
  # Do not use an outdated sidecar when no physically updated segment exists.
  physical=physical and uid in live
  sc=CleanSide(uid,physical);seq=spec(uid,physical)
  for r in grp.itertuples():
   a=r.arm;s=seq[r.pid-1];s=seq[s['next_id']-1] if s['kind']=='EEF' else s
   assert s['lo']==r.lo and s['reference']==r.ef
   x,v=curve(sc.pm,s);x=(x+.5)*[2,1.875]-.5
   tcp=(sc.xy[a][r.lo:r.hi+1]+.5)*[2,1.875]-.5
   valid=v&sc.pv[a][r.lo:r.hi+1].astype(bool)
   keep=valid[1:]&valid[:-1];gap=max([e-i+1 for i,e in runs(~v)]+[0])
   vel=np.diff(x,axis=0);u=np.diff(tcp,axis=0)
   use=keep&(norm(vel)>.45)&(norm(u)>.4)
   sim=(vel[use]*u[use]).sum(1)/np.maximum(1e-8,norm(vel[use])*norm(u[use]))
   ref=x-tcp;dist=norm(ref)
   # Physical proxies intentionally follow the TCP. This check only flags
   # other sources, and is a review trigger even for legitimate large objects.
   jump=float(norm(np.diff(ref,axis=0))[keep].max(initial=0))
   far=float(np.median(dist[valid])) if valid.any() else np.nan
   near=float(np.min(dist[valid])) if valid.any() else np.nan
   flag=r.physical_scope and r.source not in GRASP_SOURCES and (jump>22 or far>78 or (len(sim)>=5 and (sim>.45).mean()<.35))
   checks.append(dict(index=r.Index,valid_frac=v.mean(),gap=gap,rel_jump=jump,median_dist=far,min_dist=near,co_steps=len(sim),co_ratio=float((sim>.45).mean()) if len(sim) else None,review=flag))
 return checks
if __name__=='__main__':
 plans=pd.read_csv(D/'object_plans.csv')
 win=pq.read_table(F/'windows.parquet',columns=['episode_uid','physical']).to_pandas()
 live=set(win.loc[win.physical,'episode_uid'])
 with ProcessPoolExecutor(2) as pool:
  rows=[r for result in pool.map(run,plans.groupby('task')) for r in result]
 res=plans.join(pd.DataFrame(rows).set_index('index'))
 res.to_csv(D/'green.csv',index=False)
 print(res.groupby('source')[['review','open_while_moving']].sum())
 print(res[res.review].groupby('task').size().sort_values(ascending=False).head(10))
