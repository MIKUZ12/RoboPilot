"""Offline loader inspection. Display annotations only after constructing each original sample."""
from pathlib import Path
from .data import D,spatial,side,TrainingRows,arms,cfg
from .reader import episodes,pixels
from common import save,load
import subprocess,imageio_ffmpeg,av
import numpy as np,cv2
from html import escape
import base64
import textwrap
cv2.setNumThreads(1)
C0=(30,210,220);C1=(251,139,45);Y=(255,231,68);P=(233,239,245);B=(15,34,47)
def text(a,s,x,y,r=.48,color=P):
 cv2.putText(a,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,r,color,1,cv2.LINE_AA)
def outline(pic,pts,color):
 p=np.rint(pts).astype('i')
 if len(p)==0:return
 xy=tuple(p[-1])
 for col,w in [(B,4),(color,2)]:
  cv2.polylines(pic,[p],False,col,w,cv2.LINE_AA)
  cv2.circle(pic,xy,w+1,col,-1,cv2.LINE_AA)
def paint(a,heat,rgb):
 factor=(.8*cv2.resize(heat.astype('f'),(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR))[:,:,None].clip(0,.8)
 a[:]=(a*(1-factor)+np.array(rgb)*factor).round().astype('uint8')
def view(row,sc,s,buf,u,task,label):
 t=row['t']
 a=np.empty((668,1104,3),np.uint8);a[:]=B
 text(a,'ROBOPILOT   /   V3.7      +      ROBOTWIN CLEAN',16,24,.53,C0)
 text(a,u,514,24,.5)
 text(a,f"{t:03d}  /  {len(buf)-1:03d}",996,24,.47)
 text(a,'Clean RGB  /  3 views',16,57)
 text(a,'Issued plan  /  t',354,57)
 text(a,'Reference  /  at issue or earlier',772,57)
 a[70:454,16:336]=buf[t]
 def resize(v):return cv2.resize(v,(400,320))
 now=a[70:390,354:754];now[:]=resize(buf[t,:256])
 ref=a[70:326,772:1092]
 ref[:]=(24,49,61)
 refid=None;words=[]
 for i,arm in enumerate(arms):
  for j,present in enumerate(s['entity_present'][i]):
   if not present:continue
   path=s['entity_paths'][i,j,s['point_present'][i,j]]
   color=C0 if s['entity_types'][i,j]==1 else C1
   outline(now,path*1.25,color)
   if s['reference_present'][i,j] and refid is None:
    from v36_dataset import issued
    refid=list(issued(row,label))[i][j]['reference_frame']
    ref[:]=buf[refid,:256]
    paint(ref,s['reference_entities'][i,j],Y)
  if sc.visible[arm][t]:
   center=tuple(np.round(sc.xy[arm][t]*1.25).astype('i'))
   cv2.circle(now,center,5,B,-1,cv2.LINE_AA);cv2.circle(now,center,3,(255,255,255),-1,cv2.LINE_AA)
  plan='>'.join('EEF' if j==1 else 'OBJ' for j in s['entity_types'][i] if j) or 'NONE'
  words.append(f"{arm[0].upper()}  {plan}")
 if refid is None:text(ref,'No object reference',76,127,.5)
 text(a,'First valid reference shown' if refid is not None else 'No reference supplied',772,350)
 if refid is not None:text(a,'frame '+str(refid),772,371)
 text(a,'   /   '.join(words),772,397,.45,C0)
 text(a,row['quality'],772,419,.45)
 text(a,'TCP plan',354,415,.44,C0)
 text(a,'Object plan',459,415,.44,C1)
 text(a,'Measured TCP',600,415,.44)
 text(a,'TRAINING INSTRUCTION  /  SEEN #1',16,490,.47,C0)
 for k,chunk in enumerate(textwrap.wrap(task,35)[:6]):text(a,chunk,16,519+21*k,.43)
 for i,step in enumerate(cfg['anchors']):
  x=354+376*i
  text(a,'True RGB +'+str(step)+'   /   SEP targets',x,448,.46)
  panel=a[460:652,x:x+360]
  panel[:]=(24,49,61)
  if t+step>=len(buf):
   text(panel,'Out of range',106,94)
   continue
  target=s['future_gpm_target'][i,:,:,:32]
  valid=s['future_gpm_valid'][i,:,:,:32]
  assert not np.any(target[~valid])
  frame=buf[t+step,:256].copy()
  for arm in range(2):
   for j,present in enumerate(s['entity_present'][arm]):
    if present:paint(frame,target[arm,j],C0 if s['entity_types'][arm,j]==1 else C1)
   paint(frame,target[arm,-1],Y)
  panel[:,:240]=cv2.resize(frame,(240,192),interpolation=cv2.INTER_AREA)
  text(panel,'Path',252,32,.45,C0)
  text(panel,'ON' if valid[:,:-1].any() else 'OFF',252,57)
  text(panel,'Entity',252,111,.45,Y)
  text(panel,'ON' if valid[:,-1].any() else 'OFF',252,136)
 a[662:666,:int(1104*(t+1)/(len(buf)-1))]=C0
 return a
def main():
 ds=TrainingRows()
 root=D/'reports/clips'
 root.mkdir(exist_ok=True)
 meta=[]
 tasks=['stack_blocks_three','pick_dual_bottles','put_object_cabinet','open_microwave']
 import pyarrow.compute as pc
 eps={e['episode_uid']:e for e in episodes()}
 for task in tasks:
  tab=ds.table.filter(pc.equal(ds.table['task_name'],task))
  df=tab.select(['episode_uid','left_reference_present','right_reference_present','quality']).to_pandas()
  score=(df.left_reference_present.astype(int)+df.right_reference_present.astype(int))*5+df.quality.isin(['Core','Transition'])
  u=score.groupby(df.episode_uid).sum().idxmax()
  rows=tab.filter(pc.equal(tab['episode_uid'],u)).to_pylist()
  ep=eps[u];sc,seq=side(u);buf=pixels(Path(ep['episode_path']));prompt=load(Path(ep['instruction_file']))['seen'][0]
  dest=root/(task+'.mp4')
  args=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-hide_banner','-loglevel','error','-f','rawvideo','-s','1104x668','-pixel_format','rgb24','-framerate','20','-i','-','-an','-vcodec','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(dest)]
  p=subprocess.Popen(args,stdin=subprocess.PIPE)
  for r in rows:p.stdin.write(view(r,sc,spatial(r,sc,seq),buf,u,prompt,seq).tobytes())
  p.stdin.close()
  assert p.wait()==0
  with av.open(str(dest)) as f:
   count=sum(1 for _ in f.decode(video=0))
  assert count==len(rows)
  meta.append(dict(episode=u,name=dest.name,instruction=prompt,frames=count))
  print(u,count,dest.stat().st_size,flush=True)
 save(root/'index.json',meta)
def embedded():
 root=D/'reports/clips';entries=[]
 for rec in load(root/'index.json'):
  vid=base64.b64encode((root/rec['name']).read_bytes()).decode()
  entries.append(f"""<details><summary>{escape(rec['episode'])}<span>{rec['frames']} 帧 · 20 fps</span></summary>
  <video controls muted playsinline preload="metadata" style="width:100%;margin-top:12px" src="data:video/mp4;base64,{vid}"></video><small>{escape(rec['instruction'])}</small></details>""")
 return ''.join(entries)
if __name__=='__main__':main()
