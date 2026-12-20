from .reader import episodes,D,pq
from common import save
import pandas as pd,numpy as np,json
from pathlib import Path
root=D/'manifests';report=D/'reports'
def stats():
 cf=pq.read_table(root/'windows.parquet').to_pandas()
 orig=pq.read_table(D.parent/'robopilot_v3_7_data/manifests/windows.parquet',columns=['episode_uid','quality','task_name']).to_pandas()
 assert not set(cf.episode_uid)&set(orig.episode_uid)
 assert not cf.duplicated(['episode_uid','t']).any()
 data=[]
 for r in episodes():
  uid=r['episode_uid'];seq=json.loads((D/'annotations'/(uid+'.json')).read_text())['segments']
  with np.load(D/'annotations'/(uid+'.npz')) as z:
   for s in seq:
    if s['kind']!='OBJECT':continue
    arm=s['arm'];l,h=s['lo'],s['hi'];ref=s['reference']
    flags=z[arm+'_projection_valid'][l:h+1]
    data.append(dict(uid=uid,task=r['task_name'],arm=arm,source=s['source'],lo=l,hi=h,instance=s['instance'],
                    offscreen=int((~flags).sum()),in_view=int(flags.sum()),reference=s['reference_frame'],
                    masks=sum(ref+'_'+str(i) in z for i in range(l,h+1))))
 df=pd.DataFrame(data);df.to_csv(report/'object_evidence.csv',index=False)
 x=pd.read_csv(root/'coverage.csv').set_index('task_name')
 x['original_windows']=orig.groupby('task_name').size()
 x['original_guided']=orig[orig.quality.isin(['Core','Transition'])].groupby('task_name').size().fillna(0)
 x['mixed_windows']=x.original_windows+x.windows;x['mixed_guided']=x.original_guided+x.guided
 x['mixed_coverage']=x.mixed_guided/x.mixed_windows
 x['offscreen_object_segments']=df[df.offscreen>0].groupby('task').size()
 x['offscreen_object_segments']=x.offscreen_object_segments.fillna(0).astype(int)
 x.to_csv(report/'coverage_by_task.csv')
 rows=[]
 for key,sub in [('original',orig),('cf',cf)]:
  rows.append(dict(source=key,episodes=sub.episode_uid.nunique(),windows=len(sub),guided=sub.quality.isin(['Core','Transition']).sum(),**sub.quality.value_counts().to_dict()))
 vals=pd.DataFrame(rows).set_index('source')
 vals.loc['combined']=vals.sum()
 vals['coverage']=vals.guided/vals.windows;vals.to_csv(report/'sources.csv')
 info=dict(cf_frames=sum(r['episode_length'] for r in episodes()),cf_object_segments=len(df),with_reference=int((df.reference>=0).sum()),offscreen_object_segments=int((df.offscreen>0).sum()),source_counts=df.source.value_counts().to_dict(),frames_with_mask=df.masks.sum(),visible_tcp_frames=df.in_view.sum(),cf_object_windows=x.object.sum(),cf_paired_windows=x.paired.sum(),cf_reference_windows=x.reference.sum(),sources=vals.to_dict('index'),paired_metadata=sum(bool(r['related_case']) for r in episodes()))
 save(report/'summary.json',info)
 print(vals.to_string());print({k:v for k,v in info.items() if k!='sources'})
if __name__=='__main__':stats()
