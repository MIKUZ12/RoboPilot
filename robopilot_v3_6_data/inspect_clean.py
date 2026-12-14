"""Review measured motion on RGB. The outline is the observed instance in this frame."""
from preview import *
import pandas as pd
def review():
 dest=O/'reports/visualizations'
 events=pd.read_csv(O/'reports/clean_plans.csv')
 eps=pd.read_parquet(M/'episodes.parquet').set_index('episode_uid')
 sample=events[events['size']>0].sort_values('size',ascending=False)
 output=[]
 for task,sub in sample.groupby('task'):
  targets=sub.drop_duplicates('object_id').head(3)
  for r in targets.itertuples():
   s=spec(r.uid)[r.id-1];sc=side(r.uid)
   x,ok=curve(sc.pm,s);xy=np.rint((x+.5)*[2,1.875]-.5).astype(np.int32)
   shots=[]
   with h5py.File(eps.loc[r.uid].episode_path) as f:
    for t in (r.lo,(r.hi+r.lo)//2,r.hi):
     im=canvas(f,t);m=sc.mask(r.effect,t)
     if m is not None:
      contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
      cv2.drawContours(im,contours,-1,(255,233,62),2)
     cv2.polylines(im,[xy],False,green,2,cv2.LINE_AA)
     if ok[t-r.lo]:cv2.circle(im,xy[t-r.lo],5,(255,255,255),-1,cv2.LINE_AA)
     shots.append(cv2.resize(caption(im,f'{task}   {r.uid[-3:]} / {t}'),(400,300)))
   strip=np.hstack(shots)
   Image.fromarray(strip).save(dest/f'track_{task}_{r.uid[-3:]}_{r.lo}.jpg',quality=94)
   if r.Index==sub.index[0]:output.append(strip)
 for i in range(0,len(output),5):
  Image.fromarray(np.vstack(output[i:i+5])).save(dest/f'clean_tracks_{i//5}.jpg',quality=94)
if __name__=='__main__':review()
