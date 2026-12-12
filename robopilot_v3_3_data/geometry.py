from common import *
import yaml,h5py
from scipy.spatial.transform import Rotation
rules=yaml.safe_load((C/'annotation_rules.yaml').read_text())
def geometry(h):
 cam=h['vision/cam_head'];K=cam['intrinsic_matrix'][:];E=cam['extrinsic_matrix'][:]
 height,width=cam['shape'][:2]
 W=np.diag([1.,-1.,-1.,1.])@np.linalg.inv(E)
 stable=abs(E-E[0]).max()<=rules['head_delta']
 z=dict(camera_metadata=json.dumps(dict(world_to_camera='diag(1,-1,-1,1) @ inverse(C2W)',hw=[int(height),int(width)],stable=bool(stable),tcp_local_m=[rules['tcp_m'],0,0])),intrinsic=K,extrinsic=E)
 for a in arms:
  p=h['state/'+a+'_ee_poses'][:]
  tcp=p[:,:3]+Rotation.from_quat(p[:,[4,5,6,3]]).apply([rules['tcp_m'],0,0])
  xyz=(W[:,:3,:3]@tcp[:,:,None])[:,:,0]+W[:,:3,3]
  uv=xyz@K.T;uv=uv[:,:2]/uv[:,2:]
  in_view=((uv>=0)&(uv<[width,height])).all(1)
  valid=in_view&(xyz[:,2]>0)&np.isfinite(uv).all(1)&stable
  for k,v in dict(tcp_3d=tcp,tcp_2d=uv,canvas=(uv+.5)*[320/width,256/height]-.5,depth=xyz[:,2],in_view=in_view,projection_valid=valid,gripper=h['state/'+a+'_ee_joint_states'][:,0]).items():z[a+'_'+k]=v
 return z
def overlay(im,z,i):
 for a,c in zip(arms,[(0,245,255),(255,95,20)]):
  pt=np.rint(z[a+'_tcp_2d'][i]).astype(int)
  cv2.circle(im,pt,7,c,2);cv2.drawMarker(im,pt,c,cv2.MARKER_CROSS,7,1)
  cv2.putText(im,a[0].upper(),tuple(pt+[7,-6]),0,.55,c,2)
 return im
if __name__=='__main__':
 rows=[]
 for task in ['stack_blocks','swap_T','deposit_coin']:
  with h5py.File(H/task/'arx_x5/data/episode_0000000.hdf5','r') as h:
   z=geometry(h);ims=[]
   for i in [0,36,60,115]:
    im=decode(h['vision/cam_head/colors'][i])
    ims.append(cv2.resize(overlay(im,z,i),(400,300)))
    print(task,i,[(z[a+'_tcp_2d'][i].round(1).tolist(),round(z[a+'_gripper'][i],2)) for a in arms])
   rows.append(np.hstack(ims))
 cv2.imwrite(str(R/'projection.jpg'),np.vstack(rows)[:,:,::-1])
