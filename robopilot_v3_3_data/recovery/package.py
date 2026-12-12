from common import *
import pandas as pd,shutil,zipfile,sys
O=ROOT/'recovery';dst=Path('/mnt/data')
w=pd.read_parquet(O/'base_candidates.parquet')
c=pd.read_parquet(O/'cycles.parquet')
a=w[w.verified].copy();assert not a.duplicated(['uid','t']).any()
a=a[['uid','task','t','pure','has_plan']].rename(columns={'uid':'episode_uid','task':'task_name','pure':'base_only_episode','has_plan':'prior_plan_at_t'})
for arm in arms:
 x=c[c.only_track & c.strong & (c.arm==arm)]
 positions={}
 for row in x.itertuples():
  for i in range(row.lo,row.hi-31):
   positions[row.uid,i]=(row.lo,row.close,row.end,row.release,row.hi,row.effect)
 for k,key in enumerate(['start','close','last_closed','release','stop','candidate']):
  a[arm+'_'+key]=pd.array([positions.get((u,i),(None,)*6)[k] for u,i in zip(a.episode_uid,a.t)],dtype='string' if k==5 else 'Int32')
assert (a.left_start.notna()|a.right_start.notna()).all()
a.to_parquet(O/'priority.parquet',index=False,compression='zstd')
print(a.groupby(['base_only_episode','prior_plan_at_t']).size(),len(a))
# The V3.4 builder needs only the index, without optional galleries or /mnt/data.
if '--index-only' in sys.argv:
 sys.exit(0)
for f in ['examples.jpg','mask_check.jpg','priority.parquet','report.md','window_by_task.csv','causes.csv']:
 shutil.copyfile(O/f,dst/('v33_recovery_'+f))
with zipfile.ZipFile(dst/'v33_recovery_audit.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir():
  if p.is_file() and p.suffix in ['.md','.py','.csv','.json','.parquet','.jpg']:z.write(p,p.name)
print((dst/'v33_recovery_audit.zip').stat().st_size)
