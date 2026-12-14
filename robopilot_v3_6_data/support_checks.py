"""Assess whether the three remaining tasks have a usable 2D object track."""
from build import *
import pandas as pd
out=[]
for t in ('press_by_number','fold_clothes','match_and_pick_from_conveyor'):
 for ep in jobs()[t]:
  uid=ep['episode_uid'];d=A/uid;seq=sequence(uid)
  rec=dict(task=t,uid=uid);out.append(rec)
  if t.startswith('match'):
   rec.update(has_lift_hold=any(s['role']=='lift_hold' for s in seq));continue
  actors=load(d/'arm_object_associations.json')
  with np.load(d/'object_tracks.npz') as z:
   if t=='fold_clothes':
    # An LK index may refer to a different point after every new generation.
    total=stable=0
    for s in seq:
     if s['role']!='carry':continue
     total+=1
     for a in actors:
      l,h=a['candidate'];ef=a['effect_id'];sl=slice(s['lo']-l,s['hi']-l+1)
      if s['lo']<l or s['hi']>h:continue
      gen=z[ef+'_point_generation'][sl];vis=z[ef+'_point_visibility'][sl]
      if len(set(gen))==1 and gen[0]>=0 and np.any(vis.all(0)):stable+=1;break
    rec.update(carry_segments=total,continuous_lk=stable)
   else:
    dists=[];all_seg=0
    for a in actors:
     l,h=a['candidate'];ef=a['effect_id'];x=z[ef+'_representative_track'];ok=z[ef+'_mask_validity']
     for s in seq:
      if s['role']!='press_down' or not l<=s['lo']<s['hi']<=h:continue
      all_seg+=1;i=s['lo']-l;j=s['hi']-l
      if ok[i] and ok[j]:dists.append(float(norm(x[i]-x[j])))
    rec.update(downs=all_seg,visible_both=len(dists),under_8px=sum(d<8 for d in dists))
df=pd.DataFrame(out);df.to_csv(O/'reports/spatial_limits.csv',index=False)
print(df.drop(columns='uid').groupby('task').sum().to_string())
