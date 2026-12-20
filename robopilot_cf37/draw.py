"""Visualize actual loader points, not substitute RGB or new camera pixels."""
import cv2,numpy as np,h5py,base64,sys
from common import decode
from .reader import episodes,D,pq
from .data import spatial,side
def plot(rgb,paths):
 # Split exactly at the camera boundaries, using a dark dashed margin.
 image=np.full((480,960,3),(34,25,19),np.uint8)
 image[:,160:800]=rgb
 for color,path in paths:
  xy=(path+.5)*[2,480/256]-.5+[160,0]
  for a,b in zip(xy,xy[1:]):
   d=np.linalg.norm(b-a)
   for t in np.arange(0,d,12):
    p,q=[np.rint(a+(b-a)*v/d).astype('i') for v in (t,min(d,t+7))]
    cv2.line(image,p,q,(10,12,16),6,cv2.LINE_AA);cv2.line(image,p,q,color,3,cv2.LINE_AA)
  line=np.rint(xy-[160,0]).astype('i')
  for c,w in [((10,12,16),6),(color,3)]:cv2.polylines(image[:,160:800],[line],False,c,w,cv2.LINE_AA)
  cv2.circle(image,np.rint(xy[0]).astype('i'),5,color,-1)
  cv2.circle(image,np.rint(xy[-1]).astype('i'),7,color,3)
 for x in (159,800):cv2.line(image,(x,0),(x,479),(116,125,137),1)
 return image
def make(task,table):
 r=next(x for x in episodes() if x['task_name']==task);uid=r['episode_uid']
 group=table[table.episode_uid==uid];sc,seq=side(uid)
 rows=group[(group.left_segments>0)|(group.right_segments>0)]
 obj=rows[(rows.left_segments==2)|(rows.left_entity=='OBJECT')|(rows.right_segments==2)|(rows.right_entity=='OBJECT')]
 if len(obj):rows=obj
 if not len(rows):return
 first=rows.iloc[0];which='left' if first.left_plan_id else 'right';rows=rows[rows[which+'_plan_id']==first[which+'_plan_id']]
 if task=='fill_pen_holder':
  with np.load(D/'annotations'/(uid+'.npz')) as z:
   out=np.flatnonzero(~z[which+'_projection_valid'])
   outside=rows[rows.t.isin(out)]
   if len(outside):mid=outside.iloc[len(outside)//2]
   else:mid=rows.iloc[len(rows)//2]
 else:mid=rows.iloc[len(rows)//2]
 frames=[]
 with h5py.File(r['episode_path']) as f:
  for row in (rows.iloc[0],mid,rows.iloc[-1]):
   row=row.to_dict();t=row['t'];s=spatial(row,sc,seq);paths=[]
   for a,i in zip(['left','right'],range(2)):
    for j,typ in enumerate(s['entity_types'][i]):
     if not typ:continue
     color=(55,253,84) if typ==2 else [(253,233,55),(33,155,255)][i]
     paths.append((color,s['entity_paths'][i,j][s['point_present'][i,j]]))
   img=plot(decode(f['vision/cam_head/colors'][t]),paths)
   cv2.putText(img,f'{task}    t={t}    {row["quality"]}',(18,27),0,.72,(255,255,255),2)
   cv2.putText(img,'EEF L / R: cyan / orange     OBJECT: green     dashed: beyond camera',(16,460),0,.64,(230,237,242),1,cv2.LINE_AA)
   frames.append(cv2.resize(img,(720,360),interpolation=cv2.INTER_AREA))
 return np.vstack(frames)
if __name__=='__main__':
 pilot='--pilot' in sys.argv
 root=D/('reports/pilot' if pilot else 'manifests')
 tab=pq.read_table(root/'windows.parquet').to_pandas()
 html=['<!doctype html><meta charset="utf-8"><title>RoboDojo CF875</title><style>body{font:16px system-ui;background:#111923;color:#def;margin:3% auto;max-width:980px}img{width:100%;max-width:720px}</style><h1>RoboDojo CF875 · V3.7</h1><p>每项抽查第 100 条。按同一臂计划选取三个时刻，另一臂独立发令。两侧深色区域是画外投影。圆点为起点，圆环为终点。</p>']
 for task in sorted(set(tab.task_name)):
  img=make(task,tab)
  if img is None:continue
  p=D/'reports'/(task+'.jpg');cv2.imwrite(str(p),img)
  html.append('<h2>'+task+'</h2><img loading="lazy" src="data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()+'">')
 (D/'reports/index.html').write_text(''.join(html))
