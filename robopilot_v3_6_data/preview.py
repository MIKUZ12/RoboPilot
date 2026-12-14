from v36_dataset import *
import h5py
from PIL import Image
colors=[(60,236,255),(255,146,31)]
green=(93,255,91)
def canvas(f,t):
 return cv2.imdecode(np.frombuffer(f['vision/cam_head/colors'][t],np.uint8),1)
def overlay(rgb,inputs):
 im=rgb.copy()
 for a in range(2):
  for j,e in enumerate(inputs['entity_types'][a]):
   if not e:continue
   p=inputs['entity_paths'][a,j][inputs['point_present'][a,j]]
   c=colors[a] if e==1 else green
   if inputs['reference_present'][a,j]:
    m=cv2.resize(inputs['reference_entities'][a,j],(640,480))>.5
    cs,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im,cs,-1,c,2)
   p=np.rint((p+.5)*[2,1.875]-.5).astype('i')
   for col,w in [((5,15,30),8),(c,4)]:
    cv2.polylines(im,[p],False,col,w,cv2.LINE_AA)
   cv2.circle(im,p[0],6,c,-1,cv2.LINE_AA)
   cv2.circle(im,p[-1],8,(5,10,20),5,cv2.LINE_AA);cv2.circle(im,p[-1],8,c,3,cv2.LINE_AA)
 return im
def caption(im,label):
 im[:42]=[16,24,38];cv2.putText(im,label,(8,29),0,.78,(245,245,245),2,cv2.LINE_AA);return im
def sheet(task,ts,name,cols=3,idx=0):
 uid=task+'__episode_%07d'%idx
 def get(file):return pq.read_table(file,filters=[('episode_uid','=',uid)]).to_pylist()
 rows=get(O/'state'/task/'windows.parquet')
 out=[]
 with h5py.File(get(V/'manifests/episodes.parquet')[0]['episode_path']) as f:
  for t in ts:
   r=rows[t];x=spatial(r);im=overlay(canvas(f,t),x)
   label='f%d %s  '%(t,r['quality'])+' / '.join('+'.join(s['role'] for s in a) or '-' for a in issued(r))
   out.append(cv2.resize(caption(im,label),(384,288),interpolation=cv2.INTER_AREA))
 Image.fromarray(np.vstack([np.hstack(out[i:i+cols]) for i in range(0,len(out),cols)])).save(O/'reports/visualizations'/name,quality=94)
if __name__=='__main__':
 sheet('fold_clothes',[2,28,35,44,87,103,119,146,189,198,212,230,237,275,282],'fold_clothes.jpg')
 sheet('fold_clothes',[4,49,91,114,150,202,216,240,290],'fold_099.jpg',idx=99)
 sheet('match_and_pick_from_conveyor',[372,392,420,430,434,447],'belt_final.jpg',idx=23)
 sheet('organize_table',[390,470,540,620,670,693],'organize_long.jpg',idx=11)
 for task,ts in [('stack_bowls',[1,35,53,68,89,164]),('fill_pen_holder',[10,109,198,437,668,833]),('cover_blocks',[1,38,55,104,114,130])]:
  sheet(task,ts,task+'.jpg')
