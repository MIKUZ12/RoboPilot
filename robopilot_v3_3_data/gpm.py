from geometry import *
from tracking import readmask
from functools import lru_cache
config=yaml.safe_load((C/'dataset.yaml').read_text())
keys=['pre','object','post']
def line(points,h=32,w=40,sigma=None,offset=0):
 out=np.zeros((h,w),'f')
 if not len(points):return out
 x=(np.asarray(points,float)+.5)*[w/320,h/256]-.5
 sigma=sigma or config['path_sigma']
 ygrid,xgrid=np.mgrid[:h,:w];grid=np.stack([xgrid,ygrid],-1)
 length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
 for i in range(max(1,len(x)-1)):
  b=min(i+1,len(x)-1);d=x[b]-x[i]
  u=np.clip((grid-x[i])@d/max(1e-12,d@d),0,1)
  dist=((grid-x[i]-u[...,None]*d)**2).sum(-1)
  progress=1 if length[-1]==0 else offset+(1-offset)*(length[i]+u*(length[b]-length[i]))/length[-1]
  np.maximum(out,np.exp(-.5*dist/sigma**2)*(.3+.7*progress),out=out)
 return out
def suffix(plan,pm,key,t):
 pts=np.array(plan[key+'_path']);prefix=plan['plan_id']+'_'+key+'_'
 if not len(pts):return [],True,0.
 frame=t-int(pm[prefix+'start'])
 if frame<0:return pts,True,0.
 arc=pm[prefix+'arc']
 if frame>=len(arc):return [],True,1.
 if not bool(pm[prefix+'valid'][frame]):return [],False,0.
 ix=pm[prefix+'indices'];p=pm[prefix+'progress'][frame]
 if frame>=ix[-1]:return pts[-1:],True,p
 k=np.searchsorted(ix,frame,side='right')-1
 lo,hi=ix[k:k+2]
 ratio=(arc[frame]-arc[lo])/max(1.e-10,arc[hi]-arc[lo])
 return np.vstack([pts[k]*(1-ratio)+pts[k+1]*ratio,pts[k+1:]]),True,p
def phase(x,t):
 if x is None:return 'Idle'
 if t<x['issue']:return 'Idle'
 if t<x['start']:return 'Pre'
 if t<=x['end']:return 'Interaction'
 if t<=x['post_end']:return 'Post'
 return 'Completed'
class Sidecar:
 def __init__(self,uid):
  self.dir=A/uid
  self.plans=load(self.dir/'complete_plans.json');self.refs=load(self.dir/'object_references.json')
  self.schedule=load(self.dir/'plan_schedule.json')
  self.entries={x['plan_id']:x for seq in self.schedule.values() for x in seq}
  with np.load(self.dir/'progress_mapping.npz') as f:self.pm=dict(f)
  with np.load(self.dir/'eef_tracks.npz') as f:self.z={a+'_'+k:f[a+'_'+k] for a in arms for k in ['canvas','projection_valid','gripper']}
  self.n=len(self.z['left_canvas'])
 def mask(self,ef,t):
  ref=self.refs[ef];k=t-ref['reference_frame']
  if k<0:return None
  m=readmask(self.dir/ref['reference_mask'],k)
  if m is None:return None
  return m.astype('f')/255
 def active(self,arm,t):
  return next((x['plan_id'] for x in self.schedule[arm] if x['issue']<=t<=x['until']),None)
 def gpm(self,ids,t):
  g=np.zeros((8,48,40),'f');valid=np.zeros_like(g,bool)
  if t>=self.n:return g,valid
  for i,pid in enumerate(ids):
   if not pid:continue
   plan=self.plans[pid];x=self.entries[pid];arm=arms[i];base=4*i
   assert plan['arm']==arm and t>=x['issue']
   for j,key in enumerate(keys):
    pts,known,p=([],True,1.) if t>x['post_end'] else suffix(plan,self.pm,key,t)
    valid[base+j,:32]=known
    if known:g[base+j,:32]=line(pts,offset=p)
   if phase(x,t)=='Interaction':
    m=self.mask(plan['effect_ref'],t)
    if m is not None:
     g[base+3,:32]=cv2.resize(m,(40,32),interpolation=cv2.INTER_AREA)
     valid[base+3,:32]=True
   elif self.z[arm+'_projection_valid'][t]:
    g[base+3,:32]=line([self.z[arm+'_canvas'][t]],sigma=config['active_sigma'])
    valid[base+3,:32]=True
  return g,valid
 def conditions(self,ids):
  maps=np.zeros((6,48,40),'f');present=np.zeros((2,3),bool);entities=np.zeros((2,256,320),'f')
  for i,pid in enumerate(ids):
   if not pid:continue
   plan=self.plans[pid];ef=plan['effect_ref'];present[i]=plan['phase_present']
   m=self.mask(ef,self.refs[ef]['reference_frame'])
   assert m is not None
   entities[i]=cv2.resize(m,(320,256),interpolation=cv2.INTER_AREA)
   for j,key in enumerate(keys):maps[3*i+j,:32]=line(plan[key+'_path'])
  return dict(complete_plan=maps,plan_present=present.any(1),phase_present=present,reference_entities=entities)
 def targets(self,ids,t):
  g,v=zip(*(self.gpm(ids,t+f) for f in config['future_offsets']))
  return dict(future_gpm_target=np.stack(g),future_gpm_valid=np.stack(v))
@lru_cache(maxsize=12)
def side(uid):return Sidecar(uid)
