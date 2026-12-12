import pandas as pd, h5py
from common import *
from PIL import Image
from pathlib import Path
out=ROOT/'recovery'
e=pd.read_parquet(out/'cycles.parquet')
w=pd.read_parquet(out/'base_candidates.parquet')
manifest={r['episode_uid']:r for r in episodes()}
samples=[]
for task in ['play_tic_tac_toe','swap_T','fill_pen_holder','insert_tubes','deposit_coin','fasten_screws','pour_balls_into_vase','fold_clothes']:
 v=w[(w.task==task)&w.pure];v=v[v.verified] if v.verified.any() else v[v.clean] if v.clean.any() else v[v.basic]
 row=v.iloc[len(v)//2];u=row.uid;t=int(row.t)
 q=e[(e.uid==u)&e.basic&(e.lo<=t)&(e.hi>=t+(32 if row.clean else 0))]
 if row.verified:q=q[q.only_track]
 a=q.iloc[0];arm=a.arm
 with np.load(A/u/'eef_tracks.npz') as f:p=f[arm+'_tcp_2d']
 cells=[]
 l,c,b,h=map(int,(a.lo,a.close,a.end,a.hi))
 path=np.rint(p[l:h+1]).astype(np.int32)
 with h5py.File(manifest[u]['episode_path'],'r') as f:
  for i in (l,c,(c+b)//2,b,h):
   im=decode(f['vision/cam_head/colors'][i])
   cv2.polylines(im,[path],False,(60,240,216),2,cv2.LINE_AA)
   cv2.circle(im,tuple(np.rint(p[i]).astype(int)),8,(255,77,31),3)
   im=cv2.resize(im,(282,212))
   cv2.rectangle(im,(0,0),(282,21),(22,31,40),-1)
   cv2.putText(im,f'{task} {arm[0]} {i}',(5,15),0,.43,(248,248,248),1,cv2.LINE_AA)
   cells.append(im)
 samples.append(np.hstack(cells))
 print(u,arm,t,l,c,b,h,a.reason)
Image.fromarray(np.vstack(samples)).save(out/'examples.jpg',quality=92)
