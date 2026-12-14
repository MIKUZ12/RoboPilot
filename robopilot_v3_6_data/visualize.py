from preview import *
from entities import side as old_side
from robopilot.dojo_guidance import font
from PIL import ImageDraw
import subprocess,os
from functools import lru_cache
OUT=O/'reports/visualizations'
cv2.setNumThreads(1)
def heat(x,h,active):
 # Bright contours are active entities. Image region only; wrist rows are masked.
 m=x['future_gpm_target'][h,:,:,:32]
 im=np.full((32,40,3),[14,23,34],'f')
 for a,arm in enumerate(m):
  for j,y in enumerate(arm):
   if (j==len(arm)-1)!=active:continue
   c=colors[a] if active else (green if x['entity_types'][a,j]==2 else colors[a])
   im=np.maximum(im,y[...,None]*np.array(c))
 return cv2.resize(im.astype('uint8'),(238,190),interpolation=cv2.INTER_CUBIC)
def movie(task='fold_clothes',ep=0):
 uid=task+'__episode_%07d'%ep
 def get(file):return pq.read_table(file,filters=[('episode_uid','=',uid)]).to_pylist()
 rows=get(O/'state'/task/'windows.parquet');old=get(V/'manifests/windows.parquet')
 out=OUT/(task+'_v35_vs_v36.mp4')
 proc=subprocess.Popen([os.environ['FFMPEG'],'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1344x928','-r','25','-i','-','-an','-c:v','libx264','-threads','2','-profile:v','baseline','-pix_fmt','yuv420p','-crf','16','-preset','veryfast','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
 sc=side(uid)
 @lru_cache(None)
 def previous(ids):return old_side(uid).inputs(ids)
 with h5py.File(get(V/'manifests/episodes.parquet')[0]['episode_path']) as f:
  for row,r in zip(rows,old,strict=True):
   t=row['t'];assert t==r['t'];rgb=canvas(f,t);x=spatial(row)
   bg=Image.new('RGB',(1344,928),'#101923');d=ImageDraw.Draw(bg)
   def label(u,v,txt,size=20,c='#f6f8ff',bold=False):
    d.text((u,v),txt,font=font(size,'-Bold' if bold else ''),fill=c)
   label(22,12,task+'    /    episode %03d'%ep,24,bold=True)
   label(1020,12,'FRAME   %03d   /   %03d'%(t,len(rows)-1),22)
   ids=tuple(r[a+'_plan_id'] if r['quality'] in ('Transition','Core') else None for a in arms)
   for j,(data,version,quality) in enumerate([(previous(ids),'V3.5   Static',r['quality']),(x,'V3.6   Stable intent',row['quality'])]):
    u=22+660*j
    label(u,54,version+'    /    '+quality,21,'#91edff',True)
    bg.paste(Image.fromarray(overlay(rgb,data)),(u,92))
   label(22,592,'V3.6   /   Intent',21,bold=True)
   for i,arm in enumerate(issued(row)):
    name='LEFT' if i==0 else 'RIGHT'
    label(22,640+61*i,name,17,colors[i],True)
    label(22,663+61*i,' + '.join(s['role'].upper() for s in arm) or 'OFF',18)
   label(22,789,'OBJECT',17,green,True)
   label(22,821,'Dot = start    Ring = goal',17)
   label(22,850,'Outline = mask at issue',17)
   label(22,880,'Review overlay only',16,'#b6c9df')
   for j,h in enumerate(cfg['anchors']):
    u=330+504*j;v=x['future_gpm_valid'][j];y=x['future_gpm_target'][j]
    label(u,593,'GPM target    /    t + %d'%h,21,bold=True)
    for act in (False,True):
     off=u+248*act
     label(off,639,'Active entity' if act else 'Path / goal',18)
     bg.paste(Image.fromarray(heat(x,j,act)),(off,676))
     state=[]
     for a in range(2):
      mask=v[a,-1] if act else v[a,:-1]
      px=y[a,-1] if act else y[a,:-1]
      phase='valid'
      if not act and mask.any():
       arm=list(issued(row))[a]
       last=path(sc,arm[-1],row[arms[a]+'_issue'])
       if t+h>=last[-1]:phase='goal'
       else:phase='path'
      state.append('masked' if not mask.any() else phase)
     label(off,878,'L '+state[0]+'   R '+state[1],16,'#b6c9df')
   proc.stdin.write(bg.tobytes())
   if task=='fold_clothes' and t in (19,35,44,103,119,198,212,230,237):bg.save(OUT/('fold_%03d.jpg'%t),quality=93)
 proc.stdin.close();assert proc.wait()==0
 print(out,flush=True)
if __name__=='__main__':
 for name in sys.argv[1:] or ['fold_clothes']:
  if name=='play_Xylophone':
   import pandas as pd
   events=pd.read_csv(O/'reports/clean_plans.csv')
   observed=events[(events.task==name)&(events['size']>0)]
   movie(name,int(observed.groupby('uid')['size'].sum().idxmax()[-7:]))
  else:movie(name)
