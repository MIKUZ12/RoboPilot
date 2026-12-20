from geometry import geometry,arms,h5py,json,np,cv2
from robopilot_cf37.reader import *
from robopilot_cf37.physics import observed,project
from dynamic import runs,norm
for r in episodes()[:35]:
 t=r['task_name']
 with h5py.File(r['episode_path']) as f:
  z=geometry(f);obs=observed(f)
  line=[]
  for k in arms:
   for a,b in runs(z[k+'_gripper']<.86):
    p=z[k+'_tcp_3d'][a:b+1]
    if not obs or not len(p): continue
    def info(o):
     q=o[a:b+1];d=norm(q-p);i=np.argmin(d)
     dp=np.diff(p,axis=0);dq=np.diff(q,axis=0);ok=(norm(dp)>.001)&(norm(dq)>.0008)
     cos=(dp*dq).sum(1)/(norm(dp)*norm(dq)+1e-12)
     return [(ok&(cos>.45)).sum(),(norm(dp)>.001).sum(),np.median(d)*1000,np.max(d)*1000,norm(np.ptp(q,axis=0))*1000,norm((project(z,o)[a:b+1]-z[k+'_tcp_2d'][a:b+1])).min()]
    line.append(k[0]+','.join(str(round(x)) for x in max([info(o) for o in obs.values()],key=lambda x:(x[0],-x[2]))))
  print(t,*line[:3])
