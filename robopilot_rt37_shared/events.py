"""V3.7 grasp-center plans from shared RGB with SAM2 and bidirectional optical flow."""
from .reader import D,uid,paths
from dynamic import cfg,arms,runs,norm,motion
from grasp37 import C,direction
from general import parts
from common import save
import numpy as np,h5py,cv2,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys,time
cv2.setNumThreads(1)
REV=2
PAIR_GAP=32
def tcp(p):
 # Steer-S1 robotwin_bbox.robotwin_endpose_to_tcp, rotation in WXYZ order.
 q=p[:,3:]/norm(p[:,3:])[:,None]
 offset=np.array([.12,0.,0.])
 t=2*np.cross(q[:,1:],offset)
 return p[:,:3]+offset+q[:,:1]*t+np.cross(q[:,1:],t)
def read(f):
 obs=f['observation/head_camera']
 K=obs['intrinsic_cv'][:];E=obs['extrinsic_cv'][:]
 assert np.max(abs(K-K[0]))<1e-4 and np.max(abs(E-E[0]))<1e-4
 z={}
 for a in arms:
  x=tcp(f['endpose/'+a+'_endpose'][:])
  h=(K@E@np.c_[x,np.ones(len(x))][:,:,None])[:,:,0]
  assert np.isfinite(h).all()
  front=h[:,2]>1e-6
  z[a+'_camera_depth']=h[:,2]
  # Finite sentinel only for segment splitting. Both projection masks reject it.
  uv=np.full((len(x),2),-1000.,dtype=float)
  uv[front]=h[front,:2]/h[front,2:]
  xy=(uv+.5)*[1.,256/240]-.5
  z[a+'_tcp_3d']=x;z[a+'_canvas']=xy;z[a+'_uv']=uv
  z[a+'_gripper']=f['endpose/'+a+'_gripper'][:]
  z[a+'_projection_valid']=front&((uv+.5>=0)&(uv+.5<[320,240])).all(1)
  z[a+'_path_valid']=front&((uv+.5>=[-80,-60])&(uv+.5<[400,300])).all(1)
 from .jaw import camera
 return z,obs['rgb'][:],camera(f)
def tracks(z):
 return {a:tuple(z[a+'_'+k] for k in ('canvas','tcp_3d','gripper','path_valid')) for a in arms}
from .visual import annotate,Segmenter
def plans(z,frames,model,jaws):
 seq=[];stats=Counter();good=annotate(model,tracks(z),z,frames,stats,jaws)
 for arm,(xy,p,g,pv) in tracks(z).items():
  mv=motion(p);n=len(p)
  def append(a,b,role,unit,**kw):
   assert b>a
   i=len(seq)+1
   item=dict(id=i,sid='rt'+str(i),arm=arm,lo=int(a),hi=int(b),role=role,kind='EEF',unit=unit,source='actual_tcp',reference='',ref_start=-1,reference_frame=-1,next_id=0,confidence=.9,uncertain=False,extended_projection=True)
   item.update(kw);seq.append(item)
  def free(l,h,after,before):
   if h<=l:return
   breaks={i for a,b in runs(g<cfg['grip_band']) if b-a+1>=cfg['min_hold'] for i in [a,b+1] if l<i<h}
   rests=[]
   for u,v in runs(~mv[l:h]):
    if v-u+1>=cfg['rest']:
     cuts=[l+u]+sorted(q for q in breaks if l+u<q<l+v+1)+[l+v+1]
     rests.extend(zip(cuts,cuts[1:]))
   for a,b in parts(xy[l:h+1],pv[l:h+1],l,h,breaks,rests,True):
    if not mv[a:b].any():continue
    role='free_motion';unit=arm+'_'+str(a)
    if before and h-b<=PAIR_GAP and not mv[b:h].any():role='approach';unit=before['unit']
    elif after and a-l<cfg['support_rest'] and not mv[l:a].any():role='withdraw';unit=after['unit']
    elif g[a]<cfg['grip_band']:unit=arm+'_closed_'+str(sum(i<=a for i in breaks))
    append(a,b,role,unit)
  prev=None;l=0
  for j,s in enumerate(v for v in good if v['arm']==arm):
   a,b=s['lo'],s['hi'];s['unit']=arm+'_effect_'+str(j)
   free(l,a,prev,s)
   pair=None
   if seq and seq[-1]['arm']==arm and seq[-1]['role']=='approach':
    v=seq[-1];i=v['hi']
    if i<=s['close']<=a and a-i<=PAIR_GAP and g[v['lo']]>=cfg['grip_band'] and not mv[i:a].any() and norm(xy[i:a+1]-xy[i]).max()<=cfg['rdp_px'] and pv[v['lo']:a+1].all() and norm(np.ptp(xy[v['lo']:i+1],axis=0))>=cfg['min_path_px']:pair=v
   ef='ref'+str(len(seq)+1)
   rf=pair['lo'] if pair and pair['lo'] in s['ref'] else min(s['ref'])
   for t,m in s['masks'].items():
    if t==rf or t>=a:z[ef+'_'+str(t)]=np.array(np.nonzero(m)[::-1],dtype=np.uint16)
   if pair and pair['lo']==rf:
    pair.update(hi=a,next_id=len(seq)+1)
   append(a,b,'object',s['unit'],kind='OBJECT',source='grasp_center',reference=ef,
    close=s['close'],last=s['last'],instance=arm+'_grasp_'+str(s['close']),ref_start=rf,reference_frame=rf,
    confidence=.8,uncertain=True,agreement=s['agreement'],matched_steps=s['matched_steps'],contact_frames=s['contact_frames'],original_contact=a)
   stats['objects']+=1
   prev=s;l=b
  free(l,n-1,prev,None)
 return seq,stats
def process(p,model):
 dest=D/'annotations'/uid(p)
 with h5py.File(p,'r') as f:z,frames,jaws=read(f)
 seq,stats=plans(z,frames,model,jaws)
 for arm in arms:
  behind=z[arm+'_camera_depth']<=1e-6
  assert not (behind & (z[arm+'_projection_valid']|z[arm+'_path_valid'])).any()
  stats['behind_camera_arm_frames']+=int(behind.sum())
 tmp=dest.with_suffix('.tmp.npz')
 np.savez_compressed(tmp,**z);tmp.replace(dest.with_suffix('.npz'))
 save(dest.with_suffix('.json'),dict(episode_uid=uid(p),segments=seq,checks=stats,revision=REV))
 return uid(p),len(seq),stats

def run(rank,world,pilot=False):
 model=Segmenter('cuda')
 todo=sorted(paths(),key=lambda p:(p.parents[3].name,int(p.stem[7:])))
 if pilot:todo=[p for p in todo if p.stem in ('episode0','episode12','episode27','episode45')]
 for p in todo[rank::world]:
  dest=D/'annotations'/uid(p)
  if dest.with_suffix('.json').exists() and dest.with_suffix('.npz').exists() and json.loads(dest.with_suffix('.json').read_text())['revision']==REV:continue
  print(*process(p,model),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),'--pilot' in sys.argv)
