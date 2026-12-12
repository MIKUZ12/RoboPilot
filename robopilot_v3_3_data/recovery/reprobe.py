"""Diagnostic only. Query SAM2 on missing, source-box-valid frames. Never update a sidecar."""
from tracking import *
from motion import runs
from PIL import Image
import pandas as pd
O=ROOT/'recovery';q=pd.read_csv(O/'gap_source.csv')
src={r['episode_uid']:r for r in episodes()}
seg=Segmenter('cuda:0')
rows=[];sheet=[]
for task in ['swap_T','play_tic_tac_toe','fill_pen_holder','insert_tubes']:
 group=q[(q.group=='other')&(q.task==task)&~q.source_block].sort_values(['uid','effect']).drop_duplicates('uid')
 group=group.iloc[np.linspace(0,len(group)-1,min(len(group),12)).astype(int)]
 for row in group.itertuples():
  r=src[row.uid];c=next(c for c in candidates(load(r['annotation_path'])) if c['effect']==row.effect)
  l,s,b=c['l'],row.start,row.end
  with np.load(A/row.uid/'object_tracks.npz') as f:m=f[row.effect+'_mask_validity'][s-l:b-l+1].copy()
  need=np.flatnonzero((~m)&c['ok'][s:b+1])+s
  if not len(need):continue
  with h5py.File(r['episode_path'],'r') as h:rgb=[decode(h['vision/cam_head/colors'][int(i)]) for i in need]
  # Each requested frame is a separate SAM prompt.
  jobs=[]
  for k,i in enumerate(need):
   ok=np.zeros(len(need),bool);ok[k]=True
   jobs.append(dict(l=k,r=k,ok=ok,box=c['box'][need]))
  seg.run(rgb,jobs);n=0;patch=None
  for k,i in enumerate(need):
   if k not in jobs[k]['key']:continue
   mask,score=jobs[k]['key'][k]
   if len(pick(mask))<rules['min_points']:continue
   m[i-s]=True;n+=1
   if patch is None:
    im=rgb[k].copy();im[mask>0]=im[mask>0]*.5+[0,120,0]
    x,y,X,Y=np.rint(c['box'][i]).astype(int)
    x0=min(max(0,(x+X)//2-82),im.shape[1]-164);y0=min(max(0,(y+Y)//2-61),im.shape[0]-122)
    patch=im[y0:y0+122,x0:x0+164].copy()
    cv2.putText(patch,str(int(i)),(5,16),0,.4,(255,255,255),1)
  if patch is not None:sheet.append(patch)
  longest=max([j-i+1 for i,j in runs(~m)] or [0])
  rows.append(dict(task=task,uid=row.uid,effect=row.effect,requested=len(need),sam_ok=n,after_gap=longest,mask_gap_ok=bool(longest<=4 and m[0] and m[-1])))
f=pd.DataFrame(rows);f.to_csv(O/'sam_probe.csv',index=False)
print(f.groupby('task').agg(dict(uid='size',requested='sum',sam_ok='sum',mask_gap_ok='sum')).to_string(),flush=True)
print(f[['requested','sam_ok','mask_gap_ok']].sum())
while len(sheet)%8:sheet.append(np.zeros_like(sheet[0]))
Image.fromarray(np.vstack([np.hstack(sheet[i:i+8]) for i in range(0,len(sheet),8)])).save(O/'mask_check.jpg')
