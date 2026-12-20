from .reader import D,episodes
import json,numpy as np,cv2,h5py
from common import decode
def montage(rows,title):
 ims=[]
 for row in rows:
  uid=row['episode_uid'];d=D/'annotations';seq=json.loads((d/(uid+'.json')).read_text())['segments']
  obj=next((s for s in seq if s['kind']=='OBJECT'),None)
  if not obj:continue
  ef=obj['reference'];rf=obj['reference_frame'];l,h=obj['lo'],obj['hi'];a=obj['arm']
  with np.load(d/(uid+'.npz')) as z,h5py.File(row['episode_path']) as f:
   chosen=[t for t in range(l,h+1) if ef+'_'+str(t) in z]
   pair=seq[obj['pair']-1] if obj['pair'] else None
   strip=[]
   for t in [rf if rf>=0 else l,chosen[len(chosen)//2] if chosen else (l+h)//2]:
    img=decode(f['vision/cam_head/colors'][t]);key=ef+'_'+str(t)
    if key in z:
     x,y=z[key];img[y,x]=.38*img[y,x]+np.array([25,158,30])
    if obj['source']=='grasp_center':p=z[a+'_tcp_2d'][l:h+1]
    else:p=z['uv_'+obj['instance']][l:h+1]
    cv2.polylines(img,[np.rint(p).astype('i')],False,(30,245,50),2)
    if pair and pair['next_id']:cv2.polylines(img,[z[a+'_tcp_2d'][pair['lo']:l+1].astype('i')],False,(255,234,0),2)
    pos=z['uv_'+obj['instance']][t];cv2.drawMarker(img,np.rint(pos).astype('i'),(0,0,255),cv2.MARKER_CROSS,10,1)
    txt=row['task_name']+' '+str(t)+' '+str(len(chosen))+'/'+str(h-l+1)
    cv2.putText(img,txt,(12,108),0,.7,(255,255,255),2)
    strip.append(cv2.resize(img[85:440],(320,178)))
   ims.append(np.hstack(strip))
 if len(ims)%2:ims.append(np.zeros_like(ims[0]))
 cv2.imwrite(str(D/'reports'/title),np.vstack([np.hstack(ims[j:j+2]) for j in range(0,len(ims),2)]))
if __name__=='__main__':montage(episodes()[:35],'sample.jpg')
