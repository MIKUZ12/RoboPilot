import numpy as np
def jaw(states):
    q=states.reshape(-1,2,8)[:,:,3:7]
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    off=np.array([.12,0.,0.])
    t=2*np.cross(q[:,:,1:],off)
    return states.reshape(-1,2,8)[:,:,:3]+off+q[:,:,:1]*t+np.cross(q[:,:,1:],t)
