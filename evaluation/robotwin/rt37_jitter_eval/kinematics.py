"""RoboTwin public EEF state and camera calibration. Never read objects from simulation."""
from .common import ARMS
import numpy as np
def project(obs):
    poses=obs['state'].reshape(2,8)
    q=poses[:,3:7]
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    # EEF is in native WXYZ. Project the link6 + 12 cm jaw center, as in training.
    off=np.array([.12,0.,0.])
    t=2*np.cross(q[:,1:],off)
    xyz=poses[:,:3]+off+q[:,:1]*t+np.cross(q[:,1:],t)
    h=(obs['K']@obs['E']@np.c_[xyz,np.ones(2)].T).T
    uv=h[:,:2]/np.maximum(h[:,2:],1e-6)
    uv[h[:,2]<=1e-6]=-1e3
    return xyz,(uv+.5)/[320,240]
def summarize(obs):
    xyz,p=project(obs)
    return {a:dict(jaw_center_xy=p[i].round(4).tolist() if ((p[i]>-.5)&(p[i]<1.5)).all() else None,
                    open_fraction=round(float(obs['state'][8*i+7]),3)) for i,a in enumerate(ARMS)}
