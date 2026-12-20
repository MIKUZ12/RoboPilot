"""Approximate Aloha AgileX distal-link envelope in pixels, for rejecting gripper leakage.

Kinematics from the dataset EEF, camera matrices and Aloha AgileX URDF fl/fr_link6-8.
The gripper control is a drive target. Actual finger spacing under contact is unknown.
Use the projected band only to veto neutral robot pixels, never as a target mask.
"""
import numpy as np,cv2
from scipy.spatial.transform import Rotation
def box(x,y,z):
 return np.stack(np.meshgrid(x,y,z),axis=-1).reshape(-1,3)/1000.
BASE=np.vstack([box([-40,35],[-27,27],[-28,28]),box([44,65],[-29,29],[-29,29])])
SENSOR=box([39,61],[-31,30],[-62,-18])
CROSS=box([50,80],[-87,87],[-12,12])
def bounds(g):
 # Local link6 x is the tool direction, local y is finger travel.
 stroke=max(0.,float(g)*55.-10.)
 # A held prop can stop the fingers early. Widen the envelope only.
 lo=max(0.,stroke-4);hi=max(stroke+3,35)
 tip=np.vstack([box([69,92],[lo+8,hi+37],[-30,30]),
                box([93,120],[lo,hi+21],[-19,19]),
                box([120,155],[lo,hi+10],[-12,12])])
 return BASE,SENSOR,SENSOR*[1,1,-1],CROSS,tip,tip*[1,-1,1]
def matrix(poses,E,K):
 rot=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
 h=K@E
 return np.concatenate((h[:,:3]@rot,(poses[:,:3]@h[:,:3].T+h[:,3])[:,:,None]),axis=2)
def project(mat,g):
 hull=np.zeros((240,320),np.uint8)
 for k,part in enumerate(bounds(g)):
  h=part@mat[:,:3].T+mat[:,3]
  if h[:,2].max()<.025:continue
  xy=np.rint(h[:,:2]/np.maximum(.025,h[:,2:])-.5).clip(-8000,8000).astype(np.int32)
  cv2.fillConvexPoly(hull,cv2.convexHull(xy),1)
 return hull
def camera(f):
 cam=f['observation/head_camera']
 return {a:(matrix(f['endpose/'+a+'_endpose'][:],cam['extrinsic_cv'][0],cam['intrinsic_cv'][0]),f['endpose/'+a+'_gripper'][:]) for a in ('left','right')}
def envelope(j,frame):
 out=np.zeros((240,320),np.uint8)
 for poses,g in j.values():
  r=poses[frame]
  v=r@[.12,0,0,1]
  if v[2]>.06 and ((v[:2]/v[2]>[-130,-130]) & (v[:2]/v[2]<[450,370])).all():
   out|=project(r,g[frame])
 return out
def veto(im,env):
 im=im.astype('i')
 hi=im.max(2);lo=im.min(2)
 gray=(hi-lo<=np.maximum(16,hi*.16))
 return (env>0)&((hi<57)|((hi<164)&gray))
