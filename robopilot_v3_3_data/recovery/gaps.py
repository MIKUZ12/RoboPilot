from common import *
import pandas as pd
from motion import runs
from concurrent.futures import ProcessPoolExecutor
O=ROOT/'recovery'
def probe(uid):
 d=A/uid
 result=[]
 with np.load(d/'object_tracks.npz') as f:
  for a in load(d/'arm_object_associations.json'):
   if not a['reasons'] or not set(a['reasons'])<={'occlusion_or_identity_gap','identity_jump','insufficient_masks'}: continue
   ef=a['effect_id'];mask=f[ef+'_mask_validity'];l=a['candidate'][0]
   start=a.get('start',l);end=a.get('end',a['candidate'][1]);m=mask[start-l:end-l+1]
   holes=runs(~m);longest=max([b-i+1 for i,b in holes] or [0])
   reason='jump_or_masks' if 'identity_jump' in a['reasons'] or 'insufficient_masks' in a['reasons'] else ('long' if longest>4 else 'endpoint')
   result.append(dict(uid=uid,effect=ef,kind=reason,longest=longest,missing=int((~m).sum()),length=len(m),fraction=float(m.mean()),endpoint=not (m[0] and m[-1])))
 return result
if __name__=='__main__':
 d=pd.read_parquet(O/'effects.parquet');u=d.uid[d.only_track].unique()
 with ProcessPoolExecutor(16) as p:out=pd.DataFrame(sum(p.map(probe,u,chunksize=8),[]))
 q=d[d.only_track].merge(out,on=['uid','effect'],validate='one_to_one')
 assert len(q)==d.only_track.sum()
 q.to_csv(O/'track_failures.csv',index=False)
 print(q.groupby(['group','kind']).agg(dict(effect='size',longest='median',fraction='median')).to_string())
 print(q[q.group=='other'].groupby(['task','kind']).size().unstack(fill_value=0).to_string())
 w=pd.read_parquet(O/'base_candidates.parquet')
 print(w[w.verified].groupby(['group','has_plan']).size())
 print(w[w.verified].groupby('task').size().nlargest(12))
 print(w[w.clean].groupby(['group','has_plan']).size())
 print(w.groupby('group')[['strict','clean','verified','exclusive','strong','clean_strong']].sum())
 print('high confidence no plan',w[w.verified&~w.has_plan].groupby('group').uid.nunique())
