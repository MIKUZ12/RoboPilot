from types import SimpleNamespace
from physical_scan import *
from v36_dataset import side,curve
from PIL import Image
from collections import Counter
import base64,html
cv2.setNumThreads(1)
def flags(g):
 g['shared']=(g.groupby(['uid','ef']).arm.transform('nunique')>1)
 g['jump']=g.rel_jump>22
 g['weak']=(g.co_steps>=5)&(g.co_ratio<.35)
 g['far']=g.median_dist>78
 g['low_visible']=g.valid_frac<.85
 g['shared_distance']=g.review&g.far&g.shared&~g.jump&~g.weak
 g['priority']=(g.review&~g.shared_distance)|g.low_visible
 return g
def render(c):
 k,r,ep,phy,wd=c
 uid=r.uid;sc=side(uid,phy);tcp=(sc.xy[r.arm]+.5)*[2,1.875]-.5
 a,b=r.lo,r.hi
 if k=='retry':
  ts=[a,r.eef_t,b];ef=r.effect;other='right' if r.arm=='left' else 'left'
  obj=None
 else:
  seq=spec(uid,phy);s=seq[r.pid-1]
  if s['kind']=='EEF':s=seq[s['next_id']-1]
  ef=s['reference'];x,v=curve(sc.pm,s)
  obj=(x+.5)*[2,1.875]-.5
  if r.jump:
   i=int(np.argmax(norm(np.diff(obj-tcp[a:b+1],axis=0))*(v[1:]&v[:-1])))
   ts=[a+i,a+i+1,b if i<len(v)//2 else a]
  elif r.low_visible:ts=[a,a+int(np.where(~v)[0][0]),b]
  else:ts=[a,(a+b)//2,b]
 imgs=[];ref=load(A/uid/'arm_object_associations.json')
 src=next(q for q in ref if q['effect_id']==ef)
 with h5py.File(ep['episode_path']) as f:
  for t in ts:
   x=cv2.imdecode(np.frombuffer(f['vision/cam_head/colors'][t],np.uint8),1)
   m=issue_mask(uid,ef,t,src['candidate'][0]) if k=='retry' else sc.mask(ef,t)
   if m is not None:
    cv2.drawContours(x,cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(84,255,135),1)
   pt=tcp[t]
   if obj is not None and v[t-a]:
    q=tuple(np.rint(obj[t-a]).astype(int))
    cv2.circle(x,q,5,(5,15,25),2,cv2.LINE_AA);cv2.circle(x,q,4,(255,255,255),2,cv2.LINE_AA)
   cv2.drawMarker(x,tuple(np.rint(pt).astype(int)),(255,194,26),cv2.MARKER_CROSS,15,2)
   label=wd[t] if t<len(wd) else '-'
   x0,y0=np.rint(pt).astype(int)
   if k!='retry' and r.far:
    crop=cv2.resize(x,(320,240))
   else:
    x0,y0=np.clip(x0-160,0,320),np.clip(y0-120,0,240);crop=x[y0:y0+240,x0:x0+320].copy()
   cv2.rectangle(crop,(0,0),(319,23),(16,26,40),-1)
   cv2.putText(crop,f'f{t}    {r.arm}    {label}',(5,17),0,.5,(235,247,255),1,cv2.LINE_AA)
   imgs.append(crop)
 strip=np.hstack(imgs)
 path=D/'visualizations'/f'{k}_{r.Index}.jpg'
 Image.fromarray(strip).save(path,quality=90)
 return path.name
def gallery():
 g=flags(pd.read_csv(D/'green.csv'));r=pd.read_csv(D/'recheck.csv')
 eps=pd.read_parquet(F/'episodes.parquet').set_index('episode_uid').to_dict('index')
 w=pd.read_parquet(F/'windows.parquet',columns=['episode_uid','physical','left_entity','right_entity','left_segments','right_segments'])
 groups=w.groupby('episode_uid').indices
 todo=[]
 for k,d in [('retry',r[r.reason=='passed']),('track',g[g.review|g.low_visible])]:
  for z in d.itertuples():
   uid=z.uid;grp=w.iloc[groups[uid]];a=z.arm
   modes=grp[a+'_entity'].to_numpy().copy()
   modes[grp[a+'_segments'].values==2]='EEF+OBJ'
   todo.append((k,SimpleNamespace(**z._asdict()),eps[uid],bool(grp.physical.iloc[0]),modes))
 (D/'visualizations').mkdir(exist_ok=True)
 with ProcessPoolExecutor(2) as pool:print(len(list(pool.map(render,todo,chunksize=3))))
if __name__=='__main__':gallery()
