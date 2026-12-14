"""Render actual input conditions on both sides; moving markers are audit only."""
from preview import *
from intent import GRASP_SOURCES
import os,subprocess,base64,pandas as pd
from PIL import ImageDraw
from robopilot.dojo_guidance import font
D=PHYSICAL/'reports';X=D/'visualizations'
cv2.setNumThreads(1)
def projection(uid,r,x,im):
 sc=side(uid,True);t=r['t'];label=[]
 for i,arm in enumerate(issued(r)):
  for s in arm:
   if s['source'] not in GRASP_SOURCES:continue
   label.append(arms[i].upper()+'   '+s['source'].replace('_',' ').upper())
   if t>s['hi']:
    label[-1]+='   /   GOAL';continue
   p,_=curve(sc.pm,s);z=np.rint((p[t-s['lo']]+.5)*[2,1.875]-.5).astype('i')
   cv2.circle(im,z,5,(10,20,30),-1);cv2.circle(im,z,3,(255,255,255),-1)
   tcp=np.rint((sc.xy[arms[i]][t]+.5)*[2,1.875]-.5).astype('i')
   cv2.drawMarker(im,tcp,(255,211,58),cv2.MARKER_CROSS,11,1,cv2.LINE_AA)
 return '   /   '.join(label)
def movie(task):
 uid=task+'__episode_0000000'
 def read(p):return pq.read_table(p,filters=[('episode_uid','=',uid)]).to_pylist()
 raw=read(M/'episodes.parquet')[0];old=read(O/'state'/task/'windows.parquet')
 rows=read(PHYSICAL/'state'/task/'windows.parquet')
 output=X/(task+'.mp4')
 proc=subprocess.Popen([os.environ['FFMPEG'],'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1344x630','-r','25','-i','-','-an','-c:v','libx264','-threads','2','-profile:v','baseline','-pix_fmt','yuv420p','-crf','16','-preset','veryfast','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
 with h5py.File(raw['episode_path']) as f:
  for r,q in zip(rows,old,strict=True):
   t=r['t'];assert q['t']==t;im=canvas(f,t)
   bg=Image.new('RGB',(1344,630),'#101923');d=ImageDraw.Draw(bg)
   d.text((22,9),task+'    /    episode 000',font=font(23,'-Bold'),fill='white')
   d.text((1025,9),'FRAME   %04d  /  %04d'%(t,len(rows)-1),font=font(21),fill='white')
   for i,(row,version) in enumerate([(q,'V3.6   /   original'),(r,'V3.6   /   physical grasp')]):
    u=22+660*i;data=spatial(row);v=overlay(im,data)
    label=projection(uid,row,data,v) if i and r.get('physical') else ''
    bg.paste(Image.fromarray(v),(u,83))
    d.text((u,46),version+'     '+row['quality'],font=font(21,'-Bold'),fill='#94eaff')
    if not i:d.text((u,577),'Green = object    Cyan = left TCP    Orange = right TCP',font=font(17),fill='white')
    else:d.text((u,574),label or 'No proxy active',font=font(17,'-Bold'),fill='#8eedac')
   d.text((682,599),'White dot = proxy     Yellow cross = TCP    (review only)',font=font(15),fill='#e9eaf1')
   if t in ([125,147,157] if task=='deposit_coin' else [58,136,146,154,637]):bg.save(X/f'{task}_{t}.jpg',quality=95)
   proc.stdin.write(bg.tobytes())
 proc.stdin.close();assert proc.wait()==0
 subprocess.run([os.environ['FFMPEG'],'-v','error','-xerror','-threads','2','-i',str(output),'-f','null','-'],check=True)
if __name__=='__main__' and '--movies' in sys.argv:
 for task in ['deposit_coin','fasten_screws']:movie(task)

def offline():
 def uri(path):
  mime='video/mp4' if path.suffix=='.mp4' else 'image/jpeg'
  return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()
 summary=load(D/'summary.json');s=summary['windows']
 page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
 <title>RoboPilot V3.6 · 夹持点引导复核</title>
 <style>body{background:#0f1722;color:#edf5ff;max-width:1344px;margin:2rem auto;padding:0 16px;font:17px/1.65 system-ui}h2,a{color:#80ecbd}img,video{display:block;width:100%;margin:16px auto;border-radius:8px}img.detail{max-width:900px}p{max-width:1000px}nav{display:flex;flex-wrap:wrap;gap:20px}table{width:100%;border-collapse:collapse;text-align:right}td,th{border-bottom:1px solid #32465c;padding:4px}td:first-child,th:first-child{text-align:left}summary{cursor:pointer}</style>
 <h1>RoboPilot V3.6 · 夹持点引导</h1><nav><a href="#coin">硬币交接</a><a href="#nut">螺帽搬运</a><a href="#examples">抓持近景</a><a href="#stats">逐任务统计</a></nav>
 <p>视频左侧是原 V3.6，右侧是按抓持状态恢复的版本。绿色是完整物体路径，青色和橙色是左右手的末端路径。右图白点是估计的物体控制点，黄色十字是实际 TCP。两点重叠时只看见十字。GOAL 表示指令保留到达的目标点。图上标记仅供审查，模型读取原始图像。</p>"""
 for task,mark,heading,description in [
 ('deposit_coin',147,'硬币交接','第 125–159 帧是左手搬运。抓取时硬币可见部分离夹爪中心约 13 像素，保留这个局部偏移。第 160 帧起只保留到达点。'),
 ('fasten_screws',154,'螺帽搬运','第 40–75 帧是右手移动蓝色螺帽，采用拟合的局部锚点。第 136–162 帧左手按一次抓持生成路径，直接使用夹爪中心。第 136–159 帧通过采样检查，后面有新的操作冲突。其他颜色和后续拧紧没有一律改成物体。')]:
  ident='coin' if task=='deposit_coin' else 'nut'
  page+=f'<h2 id="{ident}">{heading} · Episode 0</h2><p>{description}</p>'
  page+=f'<video playsinline controls preload="none" poster="{uri(X/f"{task}_{mark}.jpg")}" src="{uri(X/(task+".mp4"))}"></video>'
 page+='<h2 id="examples">各任务代表性抓持段</h2><p>每行依次为同一物理段的起点、中间和终点。白圈是代理点，绿色轮廓是可靠性检查后保留的当帧前景。缺少轮廓时物体 Mask 不参与监督。这里展示候选物理段，部分帧可能因未来动作冲突而不下发。</p>'
 for p in sorted(X.glob('examples_*.jpg')):page+=f'<img class="detail" src="{uri(p)}">'
 page+=f"""<h2 id="stats">逐任务去重窗口</h2><p>全部 {s['windows']:,} 个训练窗口均保留。含物体路径的窗口从 {s['old_obj']:,} 增至 {s['obj']:,}。代理路径包含到位后仍在有效期的目标。旧物体引导与代理可能共存。新增量按窗口去重。</p>
 <div style="overflow:auto"><table><tr><th>任务</th><th>原物体</th><th>现物体</th><th>新出现</th><th>夹爪中心</th><th>局部偏移</th><th>拟合偏移</th></tr>"""
 for r in pd.read_csv(D/'coverage.csv').itertuples():
  page+=f'<tr><td>{r.task_name}</td>'+''.join(f'<td>{v:,}</td>' for v in (r.old_obj,r.obj,r.gain,r.tcp_contact,r.local_anchor,r.fitted_anchor))+'</tr>'
 page+='</table></div><p><a href="#">回到顶部</a></p></html>'
 tmp=D/'index.tmp';tmp.write_text(page,encoding='utf-8');tmp.replace(D/'index.html')
if __name__=='__main__' and '--html' in sys.argv:offline()
