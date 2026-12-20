"""Small contact sheets to check SAM2 on real frames, never fed to training."""
from .reader import D,episodes
from .data import side
from pathlib import Path
from collections import defaultdict
import numpy as np,h5py,cv2,json,csv
def eye(f,sc,v,t,zoom=1):
 a=np.frombuffer(bytes(f['observation/head_camera/rgb'][t]),np.uint8)
 img=cv2.imdecode(a,1)[:,:,::-1].copy()
 m=sc.segment_mask(v,t)
 if m is None or not np.any(m):return np.zeros((112,112,3),np.uint8)
 u,vv=np.stack(np.nonzero(m)[::-1]).mean(1).round().astype(int)
 contour=cv2.findContours((m>0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
 cv2.drawContours(img,contour,-1,(80,255,245),1)
 x=np.clip(u-56,0,320-112);y=np.clip(vv-56,0,240-112)
 return img[y:y+112,x:x+112]
def row(ep,v):
 sc,_=side(ep['episode_uid'])
 l,h=v['lo'],v['hi']
 times=sorted([int(k.split('_')[-1]) for k in sc.masks if k.startswith(v['reference']+'_') and int(k.split('_')[-1])>=l])
 assert times and v['reference_frame']<=l
 picks=[v['reference_frame'],times[0],times[len(times)//2],times[-1]]
 with h5py.File(ep['episode_path']) as f:b=np.hstack([eye(f,sc,v,t) for t in picks])
 r=np.zeros((138,b.shape[1],3),dtype=np.uint8);r[:112]=b
 cv2.putText(r,f"{ep['episode_uid']}  {v['arm']}  {l}-{h}",(2,130),0,.42,(230,230,230))
 return r
def main():
 groups=defaultdict(list)
 for ep in episodes():
  path=D/'annotations'/(ep['episode_uid']+'.json')
  if not path.exists():continue
  seq=json.loads(path.read_text())['segments']
  for v in seq:
   if v['kind']=='OBJECT':groups[ep['task_name']].append((ep,v))
 res=D/'reports/masks';res.mkdir(exist_ok=True)
 items=[]
 for task in sorted(groups):
  g=groups[task];picks=sorted(set([0,len(g)//2,len(g)-1]))
  one=[row(*g[k]) for k in picks]
  items.append(np.hstack(one+[np.zeros_like(one[0])]*(3-len(one))))
 for i in range(0,len(items),8):
  cv2.imwrite(str(res/f'samples_{i//8}.jpg'),np.vstack(items[i:i+8]),[cv2.IMWRITE_JPEG_QUALITY,91])
 print(len(items),sum(map(len,groups.values())))
if __name__=='__main__':main()
