from shared import *
def examine():
 rows=[]
 for r in load(REP/'repair_results.json'):
  if r['reason']!='verified':continue
  u=r['uid'];ef=r['effect'];tsk,ep=u.split('__');tiles=[]
  with h5py.File(H/tsk/'arx_x5/data'/(ep+'.hdf5'),'r') as h,np.load(FIX/u/(ef+'.npz')) as z:
   cam=h['vision/cam_head/colors']
   for t in sorted(set([r['repaired'][0],r['repaired'][len(r['repaired'])//2],r['repaired'][-1]])):
    rgb=decode(cam[t]);m=cv2.imdecode(z['frame_'+str(t)],0)>0
    x,y=np.rint(np.array(np.where(m)[::-1]).mean(1)).astype(int)
    box=np.s_[max(0,y-65):max(0,y-65)+130,max(0,x-90):max(0,x-90)+180]
    before=rgb[box].copy();rgb[m]=rgb[m]*.6+[0,100,10]
    for k,col in [('forward_',(250,190,50)),('backward_',(45,190,255))]:
     for pt in z[k+str(t)]:cv2.circle(rgb,np.rint(pt).astype(int),1,col,-1)
    tiles.extend([before,rgb[box]])
  if not tiles:continue
  tile=np.hstack(tiles);top=np.zeros((24,1080,3),np.uint8);cv2.putText(top,u+' '+ef,(5,18),0,.5,(240,240,240),1)
  rows.append(np.vstack([top,cv2.copyMakeBorder(tile,0,0,0,1080-tile.shape[1],0)]))
 if rows:cv2.imwrite(str(REP/'visualizations/repairs.jpg'),np.vstack(rows)[:,:,::-1])
if __name__=='__main__':examine()
