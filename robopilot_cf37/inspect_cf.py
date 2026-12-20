from geometry import geometry,overlay,decode,arms,h5py,json,np,cv2
from robopilot_cf37.reader import *
from dynamic import runs
ims=[]
for r in episodes()[:35]:
 t=r['task_name']
 with h5py.File(r['episode_path']) as f:
  z=geometry(f);a=f['counterfactual/physics_after_action'][:];m=json.loads(f.attrs['cf_manifest'])
  print(t,a.shape[1],m['kind'],[x[0] for x in m.get('goals',[])],*[str(runs(z[k+'_gripper']<.86))[:46] for k in arms])
  if t in ('fill_pen_holder','fold_clothes','cover_blocks','deposit_coin'):
   ids=sorted([x+4 for k in arms for x,y in runs(z[k+'_gripper']<.86) if y-x>5])
   ims.append(np.hstack([cv2.resize(overlay(decode(f['vision/cam_head/colors'][i]),z,i),(320,240)) for i in [0,ids[0],ids[0]+25]]))
cv2.imwrite(str(D/'reports/check.jpg'),np.vstack(ims)[:,:,::-1])
