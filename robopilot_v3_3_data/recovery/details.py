from common import *
import pandas as pd
from collections import Counter
out=ROOT/'recovery'
w=pd.read_parquet(out/'window_audit.parquet')
d=pd.read_parquet(out/'effects.parquet')
e=pd.read_parquet(out/'cycles.parquet')
d['small_any']=(d.span_px<15)&(d.valid_ratio>=.9)&(d.gap<=4)
d['weak_obs']=(d.valid_ratio<.9)|(d.gap>4)
d['low_unknown']=d.low_motion&d.weak_obs
d['low_slow']=d.low_motion&~d.weak_obs&~d.small_any
d['track_only_uid']=d.groupby('uid').only_track.transform('all')
d.to_csv(out/'effects.csv',index=False)
ee=e[e.strict].copy()
print(d[d.group=='eight'].groupby('task')[['small_any','low_unknown','low_slow','association','weak_obs']].sum())
only=set(d.uid[d.track_only_uid])
w['episode_only_track']=w.uid.isin(only)
w['no_plan']=~w.groupby('uid').has_plan.transform('any')
w['exclusive']=False;w['no_veto']=False;w['verified']=False
# A window-level narrow attribution requires every non-idle arm to have
# a complete track-only candidate with both boundary checks.
spans=ee.groupby('uid')
for uid,idx in w[w.clean_only_track].groupby('uid').groups.items():
 s=w.loc[idx];x=spans.get_group(uid)
 valid=np.zeros(len(s),bool);allonly=np.ones(len(s),bool);allstrong=allonly.copy()
 for y in x.itertuples():
  live=(s.t.values>=y.lo)&(s.t.values+32<=y.hi)
  if y.only_track:valid|=live
  else:allonly&=~live
  if not y.strong:allstrong&=~live
 w.loc[idx,'exclusive']=valid&allonly
 w.loc[idx,'verified']=valid&allonly&allstrong
w['no_veto']=w.clean&w.group.ne('eight')
w['recoverable_originally_unplanned']=w.clean&~w.has_plan
w['one_track_uid']=w.episode_only_track&w.clean_only_track
w['strict_only_uid']=w.episode_only_track&w.only_track
print('Windows at different levels of evidence')
out2={}
for label,mask in [('eight',w.group=='eight'),('other',w.group=='other'),('pure',w.pure),('mixed_base',~w.pure&w.base),('all_base',w.base)]:
 v=w[mask];ds=d[d.uid.isin(v.uid.unique())]
 f=ds[['track','only_track','low_motion','low_displacement','small_any','low_slow','low_unknown','association','boundary','ref','projection','veto','only_veto','recorded']].sum().to_dict()
 print(label,'effects',len(ds),f)
 counts={k:[int(v[k].sum()),int(v.uid[v[k]].nunique())] for k in ['episode_only_track','one_track_uid','strict_only_uid','exclusive','verified','only_track','clean_only_track','clean','clean_strong','recoverable_originally_unplanned','no_veto','strict','strong','no_plan']}
 print(label,counts)
 out2[label]=dict(candidates=len(ds),reasons=f,windows_episodes=counts)
save(out/'breakdown.json',out2)
w[w.base].groupby(['group','task']).agg(dict(uid='nunique',t='size',**{k:'sum' for k in w.columns if k not in ('uid','t','task','group','bucket')})).to_csv(out/'window_by_task.csv')
w[w.base].drop(columns=['bucket','base']).to_parquet(out/'base_candidates.parquet',index=False,compression='zstd')
print(w[(w.group=='other')].groupby('task')[['one_track_uid','exclusive','verified','clean_only_track']].sum())
print('policy',w[w.pure].groupby(['no_plan','group'])[['strict','clean']].agg(['sum','size']))
print('episodes with reason',d.groupby('uid').agg({k:'max' for k in ['track','only_track','low_motion','low_displacement','association','boundary','ref','veto']}).join(d.groupby('uid').group.first()).groupby('group').sum().to_string())
