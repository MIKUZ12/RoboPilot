"""Find the red striking head inside the recorded mallet track, not the red key."""
from dynamic import *
import cv2,h5py,pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
def rear_shaft(rgb,p,tcp):
 # The second hand can occlude the forward shaft. Require a narrow, bright
 # wooden handle on the opposite side of the grasp on a line through the tip.
 u=(tcp-p)/norm(tcp-p);v=np.array([-u[1],u[0]])
 through=tcp+np.arange(-9,10)[:,None]*v
 dirs=through-p;dirs/=norm(dirs)[:,None]
 coords=through[:,None]+dirs[:,None]*np.arange(3,29)[:,None]
 xy=np.rint(coords[:,:,None,:]+np.array([0,-5,5])[:,None]*v).astype(int)
 if (xy<0).any() or (xy>=[640,480]).any():return False
 samples=rgb[xy[...,1],xy[...,0]].astype(int)
 r,g,b=samples[:,:,0].transpose(2,0,1)
 bright=(r>150)&(g>115)&(b>70)&(r>b+24)&(r>g)&(g>b)
 contrast=g-samples[:,:,1:,1].max(2)>32
 return bool(((bright&contrast).sum(1)>=12).any())

def locate(rgb,mask,tcp):
 x,y=np.rint(tcp).astype(int)-146;w=h=292
 x=max(0,x-10);y=max(0,y-10)
 m=mask[y:y+h+20,x:x+w+20]
 patch=rgb[y:y+h+20,x:x+w+20]
 r,g,b=cv2.split(patch.astype('int16'))
 # Magenta-red round tip, distinct from brown tabletop and wooden stem.
 red=((r>95)&(r>g+55)&(r>b+48)&(b>g+12)).astype('uint8')
 red=cv2.morphologyEx(red,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
 components=cv2.connectedComponentsWithStats(red)
 hits=[]
 for j,(X,Y,W,H,area) in enumerate(components[2][1:],1):
  if not 36<=area<=390 or not .60<=W/H<=1.65 or area<.48*W*H:continue
  p=components[3][j]+[x,y];d=norm(p-tcp)
  if not 24<=d<=142:continue
  z=components[1]==j
  sam=(m[z]>0).mean()>=.32
  # The shaft must point from the gripping arm towards this blob.
  q=np.rint(tcp+(p-tcp)*np.linspace(.24,.82,14)[:,None]).astype(int)
  if (q<0).any() or (q>=[640,480]).any():continue
  support=cv2.dilate(m,np.ones((7,7),'uint8'))
  xx,yy=(q-[x,y]).T
  good=(xx>=0)&(xx<m.shape[1])&(yy>=0)&(yy<m.shape[0])
  shaft=np.sum(support[yy[good],xx[good]]>0)>=7
  # Directly corroborate a shaft segment in RGB when a propagated mask lags.
  samples=rgb[q[:,1],q[:,0]].astype(int)
  rr,gg,bb=samples.T
  wood=(rr>145)&(gg>110)&(bb>70)&(rr>bb+24)&(rr>gg)&(gg>bb)
  if not ((sam and shaft) or (wood.sum()>=6 and 44<=d<=115)):
   if not (44<=d<=115 and rear_shaft(rgb,p,tcp)):continue
  hits.append((p,X+x,Y+y,z[Y:Y+H,X:X+W]))
 if len(hits)==1:return hits[0]
def process(ep):
 uid=ep['episode_uid'];out=O/'state/tip'/(uid+'.npz')
 if out.exists() and out.stat().st_mtime>Path(__file__).stat().st_mtime:return
 path=A/uid;items=load(path/'arm_object_associations.json')
 seq=load(O/'annotations'/(uid+'.json'));values={}
 with np.load(path/'eef_tracks.npz') as poses,h5py.File(ep['episode_path']) as f:
  for a in items:
   ef=a['effect_id'];l,h=a['candidate']
   seg=[s for s in seq if (s['role'].startswith('strike') or s['role']=='gripped_motion') and l<=s['lo']<=h and a['arms'].get(s['arm'],{}).get('source_hint')]
   if not seg:continue
   with np.load(path/'object_masks'/(ef+'.npz')) as store:
    offsets=store['offsets'];png=store['png']
   xy=np.full((h-l+1,2),np.nan,'f');crops=np.zeros((h-l+1,32,32),'u1');origin=np.zeros((h-l+1,2),'i')
   for s in seg:
    pos=poses[s['arm']+'_tcp_2d']
    for t in range(s['lo'],min(h,s['hi']+32)+1):
     k=t-l;start,end=offsets[k:k+2]
     if origin[k,0]!=0:continue
     m=cv2.imdecode(png[start:end],0) if end>start else np.zeros((480,640),np.uint8);origin[k,0]=-1
     rgb=cv2.imdecode(np.frombuffer(f['vision/cam_head/colors'][t],np.uint8),1)
     hit=locate(rgb,m,pos[t])
     if hit is None:continue
     p,x,y,z=hit
     if max(z.shape)>32:continue
     xy[k]=p;origin[k]=[x,y];crops[k,:z.shape[0],:z.shape[1]]=z*255
   values.update({ef+'_xy':xy,ef+'_crops':crops,ef+'_origin':origin})
 with out.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**values)
 out.with_suffix('.tmp').replace(out)
if __name__=='__main__':
 (O/'state/tip').mkdir(parents=True,exist_ok=True)
 eps=pq.read_table(V/'manifests/episodes.parquet',filters=[('task_name','=','play_Xylophone')]).to_pylist()
 with ProcessPoolExecutor(2) as p:list(p.map(process,eps[:int(sys.argv[1]) if len(sys.argv)>1 else None]))
