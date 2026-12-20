"""Round-trip the actual cached training data into RoboTwin's 16 EEF command fields."""
from .reader import D,episodes,reader
from benchmarks.utils.action_conversion import eef20d_to_ee16d
import h5py,numpy as np,torch
from scipy.spatial.transform import Rotation
from common import save
from concurrent.futures import ProcessPoolExecutor

def audit(es):
    r,_=reader(es[0]['task_name'],True)
    xyz=[];rot=[];grip=[];n=0
    for ep in es:
        with h5py.File(ep['episode_path']) as f:
            z=np.load(D/'states'/(ep['episode_uid']+'.npy'))
            orig=r.denormalize_action(torch.from_numpy(z))
            assert orig.shape==(len(z),20) and np.isfinite(orig).all()
            dec=np.stack([eef20d_to_ee16d(a) for a in orig])
            n+=len(z)
            for i,a in enumerate(('left','right')):
                y=dec[:,8*i:8*(i+1)]
                p=f['endpose/'+a+'_endpose'][:]
                g=f['endpose/'+a+'_gripper'][:].reshape(-1)
                xyz.append(np.linalg.norm(y[:,:3]-p[:,:3],axis=1).max())
                grip.append(np.abs(y[:,7]-g).max())
                # Compare physical WXYZ rotations, invariant to quaternion sign.
                R=Rotation.from_quat(p[:,[4,5,6,3]])
                U=Rotation.from_quat(y[:,[4,5,6,3]])
                rot.append(np.rad2deg((R.inv()*U).magnitude()).max())
    return dict(task=es[0]['task_name'],frames=n,episodes=len(es),position_m=float(max(xyz)),gripper=float(max(grip)),angle_deg=float(max(rot)))

def main():
    seq=episodes()
    tasks=sorted(set(ep['task_name'] for ep in seq))
    with ProcessPoolExecutor(8) as pool:
        a=list(pool.map(audit,[[ep for ep in seq if ep['task_name']==t] for t in tasks]))
    m={k:float(max(r[k] for r in a)) for k in ('position_m','gripper','angle_deg')}
    n={k:sum(r[k] for r in a) for k in ('episodes','frames')}
    print(n,m,flush=True)
    save(D/'reports/roundtrip.json',dict(maximum=m,counts=n,tasks=a))
    assert n==dict(episodes=2500,frames=552287)
    assert m['position_m']<2e-5 and m['gripper']<2e-5 and m['angle_deg']<.01
if __name__=='__main__':main()
