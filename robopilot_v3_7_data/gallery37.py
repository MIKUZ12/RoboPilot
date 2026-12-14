"""Self-contained visual audit of real conditions and future targets."""
from dataset37 import *
from build37 import REPORT,MAN,BASE
from reference37 import BEFORE,PEN
import pyarrow.parquet as pq
from preview import overlay,canvas
import pandas as pd,os,h5py,base64,subprocess,json
from PIL import Image
X=REPORT/'visualizations'
X.mkdir(parents=True,exist_ok=True)
CUP=(125,248,157);WHITE=(236,243,250);GRAY=(164,184,202);BG=(12,23,36)
def text(im,msg,x,y,col=WHITE,sz=.55):
 cv2.putText(im,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,col,1,cv2.LINE_AA)
def code(x,i):
 return '+'.join(['EEF' if e==1 else 'OBJ' for e in x['entity_types'][i] if e]) or '-'
def heat(x,v):
 if not v.any():
  im=np.full((80,100,3),[30,44,59],np.uint8);text(im,'off',36,46,GRAY);return im
 m=cv2.applyColorMap(np.uint8(np.clip(x[:32]*255,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1]
 return cv2.resize(m,(100,80),interpolation=cv2.INTER_NEAREST)
def render(f,q,r,focus):
 t=r['t'];sc,seq=read(*key(r));x=inputs(r);y=spatial(q)
 active=list(issued(r,seq));rgb=canvas(f,t)
 im=np.full((694,1320,3),BG,np.uint8)
 text(im,r['task_name']+'     /     Episode '+str(int(r['episode_uid'][-7:])),15,24,WHITE,.65)
 text(im,'t = %04d    |    %s'%(t,r['quality']),1017,24,GRAY,.61)
 for pos,data,title in [(14,y,'3.6   Reviewed'),(666,x,'3.7   Grasp center')]:
  v=overlay(rgb,data)
  if pos>14:
   for i,items in enumerate(active):
    for s in items:
     if s['source']=='grasp_center' and s['lo']<=t<=s['hi']:
      xy=(sc.xy[arms[i]][t]+.5)*[2,1.875]-.5
      cv2.drawMarker(v,tuple(np.rint(xy).astype(int)),(255,255,255),cv2.MARKER_CROSS,14,2)
  im[66:546,pos:pos+640]=v
  text(im,title,pos,52,CUP if pos>14 else GRAY,.59)
  def label(i):
   role=r.get(arms[i]+'_audit_role') if pos>14 else None
   if role in ('static_support','stationary_hold'):return 'OFF / HOLD'
   if role=='hold' and data['plan_present'][i]:return code(data,i)+' / GOAL'
   return code(data,i)
  text(im,'L  '+label(0)+'     R  '+label(1),pos+315,52,WHITE,.49)
 text(im,'OBJECT',14,577,CUP);text(im,'Left EEF',109,577,(60,236,255));text(im,'Right EEF',211,577,(255,146,31))
 text(im,'White cross   Current grasp center',14,610,GRAY)
 text(im,'Outline        Static reference at issue',14,636,GRAY)
 text(im,'Audit overlays only',14,668,GRAY)
 i=arms.index(focus);items=active[i]
 text(im,focus.upper()+'    /    '+code(x,i),391,577)
 if items:
  s=items[-1];rf=s.get('reference_frame',r[focus+'_issue']) if x['reference_present'][i,len(items)-1] else -1
  text(im,'Issue %d    Goal %d'%(r[focus+'_issue'],r[focus+'_goal']),391,610,GRAY)
  text(im,'Reference  '+(str(rf) if rf>=0 else 'off'),391,636,GRAY)
  text(im,s['source'],391,667,CUP)
 text(im,'GPM   +16',709,576);text(im,'GPM   +32',1010,576)
 for j in range(2):
  for z,c in enumerate([max(0,len(items)-1),-1]):
   a=709+j*301+z*126
   im[586:666,a:a+100]=heat(x['future_gpm_target'][j,i,c],x['future_gpm_valid'][j,i,c])
   text(im,'path' if not z else 'active',a,685,GRAY,.47)
 return im
def encode(uid,first,last,focus,mark,task):
 old,new,ep=frames(uid);fn=X/(task+'.mp4')
 cmd=[os.environ['FFMPEG'],'-v','error','-nostdin','-y','-f','rawvideo','-s','1320x694','-pix_fmt','rgb24','-r','25','-i','-','-an','-c:v','libx264','-profile:v','baseline','-pix_fmt','yuv420p','-threads','2','-preset','veryfast','-crf','18','-movflags','+faststart',str(fn)]
 with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc,h5py.File(ep) as f:
  for t in range(first,min(len(new),last+1)):
   im=render(f,old[t],new[t],focus)
   if task=='fill_pen_holder' and t in (134,135,215,835,836):
    Image.fromarray(im).save(X/f'hold_{t}.jpg',quality=95)
   if t==mark:Image.fromarray(im).save(X/(task+'.jpg'),quality=94)
   proc.stdin.write(im.tobytes())
  proc.stdin.close()
  assert proc.wait()==0
 subprocess.run([os.environ['FFMPEG'],'-xerror','-v','error','-i',str(fn),'-f','null','-'],check=True)
def frames(uid):
 idx=groups[uid]
 return old.iloc[idx].to_dict('records'),new.iloc[idx].to_dict('records'),eps.loc[uid].episode_path
def uri(path):
 kind='image/jpeg' if path.suffix=='.jpg' else 'video/mp4'
 return 'data:'+kind+';base64,'+base64.b64encode(path.read_bytes()).decode()
def reference_sheet():
 from PIL import Image
 before=pq.read_table(BEFORE/'windows.parquet',filters=[('episode_uid','=',PEN)]).to_pylist()
 _,now,ep=frames(PEN)
 sheet=[]
 with h5py.File(ep) as f:
  for t in (227,228,260,292,386):
   rgb=canvas(f,t)
   pair=[]
   for label,row in [('Before',before[t]),('After',now[t])]:
    x=inputs(row);ref=x['reference_present'][1].any()
    v=overlay(rgb,x)
    top=np.full((40,640,3),BG,np.uint8)
    text(top,f"{label}   t={t}   R plan {row['right_plan_id']}   Ref "+('ON' if ref else 'OFF'),12,26,CUP if label=='After' else WHITE,.65)
    pair.append(np.vstack([top,v[:405]]))
   sheet.append(np.hstack(pair))
 Image.fromarray(np.vstack(sheet)).save(X/'pen_reference_before_after.jpg',quality=95)

def page():
 stats=load(REPORT/'summary.json')['total']
 page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>RoboPilot V3.7 · 夹持与物体引导</title>
 <style>body{background:#0c1724;color:#edf5fe;max-width:1320px;margin:auto;padding:22px;font:17px/1.65 system-ui}h2,a,b{color:#8cf2bb}p{max-width:1000px}video,img{width:100%;display:block;border-radius:10px;margin:12px auto}table{width:100%;border-collapse:collapse;text-align:right}td,th{padding:6px;border-bottom:1px solid #263e55}td:first-child,th:first-child{text-align:left}summary{cursor:pointer}nav{display:flex;flex-wrap:wrap;gap:24px}</style>
 <h1>RoboPilot V3.7　夹持与物体引导</h1>
 <nav><a href="#pen">夹笔</a><a href="#screw">螺帽</a><a href="#coin">硬币交接</a><a href="#tower">搭塔</a><a href="#gallery">各任务样例</a><a href="#tasks">全量统计</a></nav>
 <p>左图与右图分别是 V3.6 复核版和 V3.7 的实际条件。绿色为物体路径，青色和橙色为左右手 EEF。轮廓来自固定参考帧，白十字为当前帧新增的夹持点。模型输入不包含叠加图。</p>
 <p>下栏为指定手臂的最后一段路径与活动实体监督，两个时刻分别对应未来第 16 和第 32 帧。off 表示该通道本次不计损失。这里只展示训练标签，不是模型预测。</p>"""
 for task,idx,first,last,focus,mark,tag,title in movies:
  page+=f'<h2 id="{tag}">{title} · 第 {idx} 条示范</h2><p>帧 {first}–{last}，下栏关注{"左" if focus=="left" else "右"}手。</p>'
  if tag=='pen':
   page+='<p>右臂在第 189–227 帧使用第 178 帧的参考。在第 228、292 帧接续搬运时撤下轮廓，绿色路径仍在。第 386 帧换笔，启用新的参考。下方按钮可直接跳转。</p>'
   page+=f'<details><summary>展开查看同一版清洗前后对照　227 / 228 / 260 / 292 / 386 帧</summary><img src="{uri(X/"pen_reference_before_after.jpg")}"></details>'
   page+='<p>左手在第 115 帧到位，保留到第 134 帧。第 135–835 帧的 OFF / HOLD 表示手仍持稳笔筒，旧路径已退出，左臂没有空间条件或 GPM 损失。第 836 帧再次移动。右臂按自身计划执行。</p>'
   page+='<nav>'+''.join(f'<button onclick="let v=this.parentElement.nextElementSibling;v.pause();v.currentTime={(t-first+.3)/25:.3f}">第 {t} 帧</button>' for t in [115,134,135,189,215,227,228,260,292,386,835,836])+'</nav>'
  page+=f'<video controls playsinline preload="metadata" poster="{uri(X/(task+".jpg"))}" src="{uri(X/(task+".mp4"))}"></video>'
 page+='<h2 id="gallery">各任务样例</h2><p>每个有新增夹持点的任务展示一个实际发令窗口。另列一条参考缺失的例子。</p>'
 for p in sorted(X.glob('case_*.jpg')):
  page+=f'<details><summary>{p.stem[5:]}</summary><img src="{uri(p)}"></details>'
 page+=f"""<h2 id="tasks">去重窗口</h2><p>保留全部 {stats['windows']:,} 个原生窗口。含物体计划的窗口从 {stats['object36']:,} 增至 {stats['object37']:,}。新增列只统计之前两臂都没有物体路径的窗口。退出列统计两臂均不再提供原物体计划的窗口。原有物体运动区间的窗口全部保留。</p><div style="overflow:auto"><table><tr><th>任务</th><th>全部窗口</th><th>旧 OBJECT</th><th>新 OBJECT</th><th>新增</th><th>退出</th><th>V3.7 有引导</th></tr>"""
 for r in pd.read_csv(REPORT/'coverage_by_task.csv').itertuples():
  page+='<tr><td>'+r.task_name+'</td>'+''.join(f'<td>{x:,}</td>' for x in [r.windows,r.object36,r.object37,r.new_object,r.lost_object,r.guided37])+'</tr>'
 (REPORT/'index.html').write_text(page+'</table></div><a href="#">回到顶部</a></html>')
movies=[('fill_pen_holder',0,104,845,'right',410,'pen','夹笔与放笔'),('fasten_screws',2,0,130,'left',52,'screw','螺帽搬运'),('deposit_coin',1,0,187,'right',61,'coin','硬币交接'),('build_tower',4,70,248,'right',130,'tower','单臂搬运与双臂搭塔')]
if __name__=='__main__':
 old,new=[pd.read_parquet(m/'windows.parquet') for m in (BASE,MAN)]
 meta=pd.read_parquet(MAN/'sampling_metadata.parquet',columns=['left_role','right_role'])
 for a in arms:new[a+'_audit_role']=meta[a+'_role']
 groups=new.groupby('episode_uid').indices
 eps=pd.read_parquet(MAN/'episodes.parquet').set_index('episode_uid')
 s=pd.read_csv(REPORT/'segments.csv');s=s[s.issued>0]
 reference_sheet()
 for task,idx,first,last,focus,mark,tag,title in movies:
  encode(task+'__episode_%07d'%idx,first,last,focus,mark,task)
 cases=list(s.sort_values('moving',ascending=False).drop_duplicates('task').itertuples())+[s[s.reference_frame<0].iloc[0]]
 for i,v in enumerate(cases):
  a,b,ep=frames(v.uid)
  t=next(j for j,r in enumerate(b) if j>=v.lo and any(s['id']==v.id for s in list(issued(r,segments(*key(r))))[arms.index(v.arm)]))
  with h5py.File(ep) as f:im=render(f,a[t],b[t],v.arm)
  title=v.task if i<len(cases)-1 else 'no_reference'
  Image.fromarray(im).save(X/('case_'+title+'.jpg'),quality=93)
 page()
