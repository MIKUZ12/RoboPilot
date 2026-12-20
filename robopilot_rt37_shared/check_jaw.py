from .jaw import *
from .reader import D,episodes
import h5py,os
def example(ep,ts):
 z=[]
 with h5py.File(ep['episode_path']) as f:
  data=camera(f)
  for t in ts:
   im=cv2.imdecode(np.frombuffer(f['observation/head_camera/rgb'][t],np.uint8),1)
   env=envelope(data,t)
   reject=veto(im,env)
   c=cv2.findContours(env,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
   dst=im[:,:,::-1].copy()
   dst[reject]=(dst[reject]//2+[30,30,120]).astype(np.uint8)
   cv2.drawContours(dst,c,-1,(0,245,255),1)
   z.append(dst)
 return np.hstack(z)
if __name__=='__main__':
 examples=[('adjust_bottle',[30,56,95]),('blocks_ranking_rgb',[34,58,97]),('open_microwave',[60,130,248]),('handover_block',[25,97,144])]
 eps={r['task_name']:r for r in episodes() if r['episode_uid'].endswith('__episode0')}
 cv2.imwrite(str(D/'reports/geometry.jpg'),np.vstack([example(eps[t],ts) for t,ts in examples]))
