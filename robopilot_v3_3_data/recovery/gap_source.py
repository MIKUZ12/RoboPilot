from common import *
from tracking import candidates,Segmenter
from motion import runs
import pandas as pd,h5py
from concurrent.futures import ProcessPoolExecutor
O=ROOT/'recovery'
def reason(r):
 uid=r['episode_uid'];d=A/uid;cs={x['effect']:x for x in candidates(load(r['annotation_path']))}
 result=[]
 with np.load(d/'object_tracks.npz') as f:
  for a in load(d/'arm_object_associations.json'):
   if set(a['reasons'])!={'occlusion_or_identity_gap'} or a['max_gap']<=4:continue
   ef=a['effect_id'];c=cs[ef];l=c['l'];s=a['start'];b=a['end'];m=f[ef+'_mask_validity'][s-l:b-l+1];ok=c['ok'][s:b+1]
   gap=max((j-i+1 for i,j in runs(~ok)),default=0)
   unknown=int((~ok).sum())
   missing=int((~m).sum())
   # Distinguish valid-box propagation gaps and unavailable source prompts.
   result.append(dict(uid=uid,effect=ef,start=s,end=b,gap=a['max_gap'],missing=missing,source_missing=unknown,source_max=gap,source_block=gap>4 or not(ok[0] and ok[-1]),box_present=missing-unknown))
 return result
if __name__=='__main__':
 d=pd.read_csv(O/'track_failures.csv');d=d[d.kind=='long']
 u=set(d.uid)
 with ProcessPoolExecutor(12) as p:out=pd.DataFrame(sum(p.map(reason,[r for r in episodes() if r['episode_uid'] in u],chunksize=6),[]))
 q=d[['uid','task','group','effect']].merge(out,on=['uid','effect'],validate='one_to_one');assert len(d)==len(q)
 q.to_csv(O/'gap_source.csv',index=False)
 print(q.groupby('group').agg(dict(uid='size',source_block='sum',missing='sum',source_missing='sum',box_present='sum')).to_string())
 print(q[q.group=='other'].groupby('task').agg(dict(uid='size',source_block='sum',missing='sum',source_missing='sum',box_present='sum')).to_string())
