from shared import *
from gpm import Sidecar,line,suffix,phase,keys,config
from functools import lru_cache
NAMES={'A':'collaborative','B':'eef_only','C':'none'}
class Plans(Sidecar):
 def __init__(self,uid):
  super().__init__(uid)
  self.uid=uid;d=DEST/uid
  self.entries={x['plan_id']:x for x in load(d/'schedule.json')}
  self.schedule={a:[x for x in self.entries.values() if x['arm']==a] for a in arms}
  self.add=load(d/'conditions.json')
  with np.load(d/'progress.npz') as f:self.pm.update(dict(f))
  self.patches={}
  for pid,p in self.add.items():
   names=keys if p['type']=='A' else ['eef']
   self.plans[pid]=dict(plan_id=pid,arm=p['arm'],phase_present=p['path_present'],effect_ref=p['reference'],**{k+'_path':v for k,v in zip(names,p['paths'])})
   if p['type']=='A' and not p.get('legacy_delta'):
    ef=p['reference']
    with np.load(FIX/uid/(ef+'.npz')) as z:self.patches[ef]={int(k[6:]):z[k] for k in z.files if k.startswith('frame_')}
 def mask(self,ef,t):
  if t in self.patches.get(ef,{}):return cv2.imdecode(self.patches[ef][t],0).astype('f')/255
  return super().mask(ef,t)
 def conditions(self,ids):
  maps=np.zeros((6,48,40),'f');present=np.zeros((2,3),bool);refs=np.zeros((2,256,320),'f');ref_ok=np.zeros(2,bool)
  modes=[]
  for i,pid in enumerate(ids):
   mode=self.entries[pid]['type'] if pid else 'C';modes.append(NAMES[mode])
   if not pid:continue
   p=self.plans[pid];ef=p['effect_ref'];present[i]=p['phase_present']
   assert p['arm']==arms[i]
   if ef:
    ref=self.refs[ef];assert ref['reference_frame']<=self.entries[pid]['issue']
    m=self.mask(ef,ref['reference_frame']);assert m is not None and m.any()
    refs[i]=cv2.resize(m,(320,256),interpolation=cv2.INTER_AREA);ref_ok[i]=True
   for j,key in enumerate(keys if mode=='A' else ['eef']):
    if present[i,j]:maps[3*i+j,:32]=line(p[key+'_path'])
  return dict(complete_plan=maps,plan_present=present.any(1),path_present=present,reference_entities=refs,reference_present=ref_ok,guidance_type=tuple(modes))
 def gpm(self,ids,t):
  g=np.zeros((8,48,40),'f');valid=np.zeros_like(g,bool)
  if not 0<=t<self.n:return g,valid
  for i,pid in enumerate(ids):
   if not pid:continue
   p=self.plans[pid];x=self.entries[pid];a=arms[i];base=4*i
   assert t>=x['issue'] and x['arm']==a
   for j,key in enumerate(keys if x['type']=='A' else ['eef']):
    if not p['phase_present'][j]:continue
    pts,known,offset=([],True,1.) if t>x['post_end'] else suffix(p,self.pm,key,t)
    if known:
     valid[base+j,:32]=True;g[base+j,:32]=line(pts,offset=offset)
   if x['type']=='A' and phase(x,t)=='Interaction':
    mask=self.mask(p['effect_ref'],t)
    if mask is not None:
     valid[base+3,:32]=True;g[base+3,:32]=cv2.resize(mask,(40,32),interpolation=cv2.INTER_AREA)
   elif self.z[a+'_projection_valid'][t]:
    valid[base+3,:32]=True;g[base+3,:32]=line([self.z[a+'_canvas'][t]],sigma=config['active_sigma'])
  return g,valid
 def targets(self,ids,t):
  g,m=zip(*(self.gpm(ids,t+h) for h in cfg['anchors']))
  return dict(future_gpm_target=np.stack(g),future_gpm_valid=np.stack(m))
@lru_cache(maxsize=10)
def sidecar(uid):return Plans(uid)
