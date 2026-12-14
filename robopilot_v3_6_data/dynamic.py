from pathlib import Path
import json,sys,numpy as np,yaml
O=Path(__file__).resolve().parent
R=O.parent
V=R/'robopilot_v3_5_data'
A=R/'robopilot_v3_3_data'/'annotations'
cfg=yaml.safe_load((O/'configs/dynamic.yaml').read_text())
arms=['left','right']
def load(f):return json.loads(Path(f).read_text())
def norm(d):return np.linalg.norm(d,axis=-1)
def runs(m):
 d=np.diff(np.r_[0,np.asarray(m,int),0])
 return list(zip(np.flatnonzero(d==1).tolist(),(np.flatnonzero(d==-1)-1).tolist()))
def record(uid):
 with np.load(A/uid/'eef_tracks.npz') as f:
  return {a:tuple(f[a+'_'+key] for key in ('canvas','tcp_3d','gripper','projection_valid')) for a in arms}
def vertices(x):
 keep=[0];stack=[(0,len(x)-1)]
 while stack:
  l,h=stack.pop()
  if h-l>1:
   u=x[h]-x[l];d=x[l+1:h]-x[l]
   err=norm(d-(d@u/max(1e-10,float(u@u))).clip(0,1)[:,None]*u)
   if err.max()>cfg['rdp_px']:
    i=l+1+int(err.argmax());stack.extend([(i,h),(l,i)]);continue
  if h>l:keep.append(h)
 return np.array(keep)
def grip_events(g):
 out=[]
 for i in np.flatnonzero(np.diff((g<.5).astype('i')))+1:
  mode='close' if g[i]<.5 else 'open'
  ok=g<=cfg['closed'] if mode=='close' else g>=cfg['opened']
  z=np.flatnonzero(ok[i:i+12])
  if len(z) and np.all(ok[i+z[0]:i+z[0]+cfg['min_hold']]) and i+z[0]+cfg['min_hold']<=len(g):
   out.append((int(i+z[0]),mode))
 return out
def motion(xyz):
 return norm(np.diff(xyz,axis=0))>cfg['step_m']
def fold(arm,track):
 xy,xyz,g,pv=track
 ev=grip_events(g)
 assert [m for _,m in ev]==['close','open']*2,(arm,ev)
 c,o,d,r=[i for i,_ in ev];move=motion(xyz)
 def add(stage,l,h,unit):
  if h<=l:return
  out.append(dict(arm=arm,kind='EEF',role=stage,lo=int(l),hi=int(h),unit=arm+'_'+unit,source='cloth_grip',confidence=.74,uncertain=True))
 out=[]
 start=np.flatnonzero(move[:c])[0]
 add('approach',start,c,'sleeve');add('carry',c,o,'sleeve')
 # A real return to home is distinct from the brief hold above the next grasp.
 at_home=(norm(xyz[o:d]-xyz[0])<cfg['home_m']) & ~move[o:d]
 stops=[(o+i,o+j) for i,j in runs(at_home) if j-i+1>=cfg['rest']]
 if stops:
  near,far=max(stops,key=lambda u:u[1]-u[0])
  h=near
  l=far+1
 else:
  lateral=np.flatnonzero(norm(xyz[o:d,:2]-xyz[o,:2])>cfg['lift_xy_m'])
  assert len(lateral) and xyz[o+lateral[0]-1,2]>xyz[o,2]+.01
  h=l=o+lateral[0]-1
 add('withdraw',o,h,'sleeve');add('approach',l,d,'hem')
 add('carry',d,r,'hem');add('withdraw',r,np.flatnonzero(move)[-1]+1,'hem')
 return out
