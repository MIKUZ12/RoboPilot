from .reader import D,episodes
import json,numpy as np,cv2,h5py,sys
from common import decode
def plot(tasks,out):
 ims=[]
 for row in episodes()[:35]:
  if row['task_name'] not in tasks:continue
  uid=row['episode_uid'];d=D/'annotations';seq=json.loads((d/(uid+'.json')).read_text())['segments']
  obj=next((s for s in seq if s['kind']=='OBJECT'),None)
  if not obj:continue
  ef=obj['reference'];rf=obj['reference_frame'];l,h=obj['lo'],obj['hi'];a=obj['arm']
  with np.load(d/(uid+'.npz')) as z,h5py.File(row['episode_path']) as f:
   chosen=[t for t in range(l,h+1) if ef+'_'+str(t) in z]
   strip=[]
   for t in [rf if rf>=0 else l,chosen[len(chosen)//2] if chosen else (l+h)//2]:
    img=decode(f['vision/cam_head/colors'][t]);key=ef+'_'+str(t)
    pos=z['uv_'+obj['instance']][t];tcp=z[a+'_tcp_2d'][max(t,l)]
    c,r=np.clip(np.rint(pos).astype('i'),90,[550,390]);cut=np.s_[r-90:r+90,c-90:c+90]
    strip.append(img[cut].copy())
    if key in z:
     x,y=z[key];img[y,x]=.38*img[y,x]+np.array([25,158,30])
    for p,col in [(pos,(0,0,255)),(tcp,(255,255,0))]:cv2.drawMarker(img,np.rint(p).astype('i'),col,cv2.MARKER_CROSS,10,1)
    strip.append(img[cut].copy())
   ims.append(np.hstack(strip))
 cv2.imwrite(str(D/'reports'/out),np.vstack(ims))
if __name__=='__main__':plot(sys.argv[1:],'detail.jpg')
