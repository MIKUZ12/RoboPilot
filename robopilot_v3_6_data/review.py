from dynamic import *
import base64, os, re, subprocess
import pandas as pd
D=O/'reports';X=D/'visualizations'
tab=pd.read_csv(D/'coverage_by_task.csv')
def write_page(name,text):
 target=D/name
 tmp=target.with_suffix('.html.tmp')
 tmp.write_text(text,encoding='utf-8')
 tmp.replace(target)

def embedded(match):
 attr,name=match.groups()
 mime={'.mp4':'video/mp4','.jpg':'image/jpeg','.csv':'text/csv;charset=utf-8','.md':'text/markdown;charset=utf-8'}[Path(name).suffix]
 payload=base64.b64encode((D/name).read_bytes()).decode('ascii')
 download=f'download="{name}" ' if attr=='href' else ''
 return f'{download}{attr}="data:{mime};base64,{payload}"'

html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>RoboPilot V3.6 训练数据复核</title>
<style>body{background:#101923;color:#eef5ff;font:17px/1.7 system-ui;margin:24px auto;width:min(96%,1344px)}video,img{width:100%;display:block;margin-bottom:24px}a{color:#83e3ff;text-decoration:none}section{border-top:1px solid #415369;margin-top:36px}nav{display:flex;gap:12px;flex-wrap:wrap}h2{margin-bottom:4px}summary{cursor:pointer}b{color:#80ecbd}</style>
<h1>RoboPilot V3.6 · 训练窗口复核</h1>
<p>青色为左臂，橙色为右臂，绿色为物体。实点表示起点，圆环表示终点。轮廓是发令时的参考 Mask，物体移走后仍标记原始起点。图中叠加内容只用于检查，模型使用原始图像。</p>
<p>视频每一帧都是独立的训练窗口。下方展示当前计划在未来两帧的监督目标。path 为有序剩余路径，goal 为到达后保留的目标点，masked 代表该通道不参与监督。到期后不切换新目标，只有可观测的原实体仍受监督。模型没有参与推理。</p>
<nav>"""
for row in tab.itertuples():
 html+=f'<a href="#{row.task_name}">{row.task_name}</a>'
html+='</nav>'
html+='<p><a href="cleaning_by_task.csv">清洗前后逐任务对照</a> · <a href="final_data_report.md">处理说明</a></p>'
videos={'fill_pen_holder':83,'deposit_coin':45,'fasten_screws':40,'play_Xylophone':294,'fold_clothes':19,'cover_blocks':38,'stack_bowls':68}
html+='<nav>对照视频 ' + ' '.join(f'<a href="#video-{task}">{task}</a>' for task in videos) + '</nav>'
for task,frame in videos.items():
 video=X/f'{task}_v35_vs_v36.mp4'
 poster=X/f'{task}_poster.jpg'
 if not poster.exists() or poster.stat().st_mtime<video.stat().st_mtime:
  subprocess.run([os.environ.get('FFMPEG','ffmpeg'),'-nostdin','-v','error','-y','-ss',str(frame/25),'-i',str(video),'-frames:v','1','-q:v','3',str(poster)],check=True)

 html+=f'<h2 id="video-{task}">{task} · 左侧 V3.5，右侧 V3.6</h2><video controls playsinline preload="none" poster="visualizations/{poster.name}" src="visualizations/{video.name}"></video>'
html+='<h2>第 19 帧收到的意图在 t+16 保留目标点，到 t+32 已失效</h2><img loading=lazy src="visualizations/fold_019.jpg"><h2>叠衣 · 第 0 条示范</h2><img loading=lazy src="visualizations/fold_clothes.jpg"><h2>叠衣 · 第 99 条示范</h2><img loading=lazy src="visualizations/fold_099.jpg">'
html+='<h2>传送带 · 只在拦截点与当前目标横向位置相符时发出路径</h2><img loading=lazy src="visualizations/belt_final.jpg">'
html+='<p>以下每个任务抽取三个有引导的窗口，图上数字为 Episode 编号和起始帧。优先展示清洗后新增的物体路径，其余选用多实体或不同时段样本。比例按全部原始窗口计算。</p>'
for r in tab.itertuples():
 html+=f'<section id="{r.task_name}"><h2>{r.task_name}</h2><p><b>{r.guided_pct:.2f}%</b> 采用引导，覆盖 {r.guided:,} / {r.windows:,} 个窗口。其中 {r.any_object_path:,} 个含物体路径，{r.dual_arm:,} 个双臂都有引导。<a href="#">回到顶部</a></p><img loading=lazy src="visualizations/sample_{r.task_name}.jpg"></section>'
html+='<h2>新增物体轨迹抽查</h2><p>每行是同一段运动的开始、中间和结束。黄色为当帧观测轮廓，白点为实测代表点，绿色为完整轨迹。此处只用于复核观测质量。</p>'
for p in sorted(X.glob('clean_tracks_*.jpg')):
 html+=f'<img loading=lazy src="visualizations/{p.name}">'
write_page('index_linked.html',html)
# Keep fragment links intact. The main page can be opened offline without its source directory.
write_page('index.html',re.sub(r'(src|poster|href)="([^#"][^"]*)"',embedded,html))
