"""Offline QA sheet, drawn from the same row and issued plan as the adapter."""
from pathlib import Path
from .data import *
from .reader import episodes,MAN
from common import save
from v36_dataset import issued
from html import escape
import cv2,base64,h5py,json,pandas as pd
from collections import Counter
def jpg(img):
 return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',img[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,86])[1]).decode()
def show(img,labels):
 return f'<svg viewBox="0 0 320 256"><image href="{jpg(img)}" width="320" height="256"/>{labels}</svg>'
def poly(points,color):
 p=' '.join(f'{x:.1f},{y:.1f}' for x,y in points)
 x,y=points[-1]
 return f'<polyline points="{p}" fill="none" stroke="#0009" stroke-width="4"/><polyline points="{p}" fill="none" stroke="{color}" stroke-width="2.35"/><circle cx="{x}" cy="{y}" r="3" fill="{color}" stroke="black"/>'
def outline(m):
 contours=cv2.findContours((m>.35).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
 out=''
 for c in contours:
  points=' '.join(f'{x},{y}' for x,y in c[:,0])
  out+=f'<polygon fill="#f9e14c66" stroke="#ffe14f" stroke-width="1" points="{points}"/>'
 return out
def panel(row,ep):
 sc,seq=side(ep['episode_uid']);t=row['t'];u=ep['episode_uid']
 x=spatial(row,sc,seq);parts=list(issued(row,seq));labels='';ref=None
 for ai,items in enumerate(parts):
  for j,item in enumerate(items):
   path=x['entity_paths'][ai,j][x['point_present'][ai,j]]
   labels+=poly(path,'#53f8f0' if item['kind']=='EEF' else '#ff994b')
   if x['reference_present'][ai,j] and ref is None:
    ref=(item['reference_frame'],outline(x['reference_entities'][ai,j]))
 with h5py.File(ep['episode_path']) as f:
  def frame(i):
   a=cv2.imdecode(np.frombuffer(bytes(f['observation/head_camera/rgb'][i]),np.uint8),1)
   return cv2.resize(a,(320,256))
  def slot(title,body):return f'<figure>{body}<figcaption>{title}</figcaption></figure>'
  frames=[slot(f'发令参考 · {ref[0]}',show(frame(ref[0]),ref[1])) if ref else slot('无物体参考','<svg viewBox="0 0 320 256"></svg>'),slot(f'窗口起点 · {t}',show(frame(t),labels))]
  for bi,h in enumerate(cfg['anchors']):
   k=t+h
   if k>=sc.n:frames.append(slot('已到示范末尾','<svg viewBox="0 0 320 256"></svg>'));continue
   dots=''
   for ai,a in enumerate(arms):
    if sc.visible[a][k]:
     xx,yy=sc.xy[a][k]
     dots+=f'<circle cx="{xx}" cy="{yy}" r="3.5" fill="#fff" stroke="#172225" stroke-width="1.5"/>'
   frames.append(slot(f'实际未来 +{h} · {k}',show(frame(k),dots)))
 prompt=load(Path(ep['instruction_file']))['seen'][0]
 return f'<div class="grid">{"".join(frames)}</div><small>{escape(u)} · {row["quality"]} · {escape(prompt)}</small>'
def main():
 result=load(D/'reports/verify.json');a=result['checks']
 source=load(D/'reports/integrity.json')
 df=pd.read_csv(MAN/'coverage.csv').set_index('task_name')
 ds=TrainingRows();rows=episodes()
 cards=[];start=0
 for task,r in df.iterrows():
  eps=[e for e in rows if e['task_name']==task]
  n=int(r.windows)
  tab=ds.table.slice(start,n).to_pandas();start+=n
  assert len(eps)==50 and set(tab.task_name)=={task}
  guided=tab.quality.isin(['Core','Transition'])
  pair=(tab.left_segments==2)|(tab.right_segments==2)
  have=tab.left_reference_present|tab.right_reference_present
  at_issue=(tab.t==tab.left_issue)|(tab.t==tab.right_issue)
  score=8*pair+4*have+2*guided+at_issue
  row=tab.loc[score.idxmax()].to_dict()
  ep=next(x for x in eps if x['episode_uid']==row['episode_uid'])
  cards.append(f'<details><summary>{escape(task)}<span>{n:,} 窗口　引导 {r.coverage:.1%}　物体 {int(r["object"]):,}　配对 {int(r.paired):,}</span></summary>{panel(row,ep)}</details>')
 assert start==len(ds)
 sums=df.sum(numeric_only=True).astype(int)
 save(D/'reports/summary.json',dict(**a,**{k:int(sums[k]) for k in ['guided','object','paired','reference']},verified_source=source))
 stats=''.join(f'<div><b>{v:,}</b>{k}</div>' for k,v in [('任务',a['tasks']),('专家示范',a['episodes']),('原生窗口',len(ds)),('有效空间引导',sums.guided),('含物体计划',sums['object']),('接近与搬运配对',sums.paired)])
 bars=''.join(f'<i style="width:{a[k]/len(ds):.4%};background:{c}"></i>' for k,c in zip(['Core','Transition','Conflict','NoGuidance'],['#0b5459','#36a99c','#d79154','#b1bec7']))
 table=''.join(f'<div><b>{a[k]:,}</b>{k} · {a[k]/len(ds):.1%}</div>' for k in ['Core','Transition','Conflict','NoGuidance'])
 from .videos import embedded
 clips=embedded()
 round_trip=load(D/'reports/roundtrip.json')['maximum']
 checks=load(D/'reports/mask_audit.json')
 cnt=checks['current_carry_masks']
 assert checks['current_segments']==a['objects']
 qa=''.join(f'<img style="width:100%;height:auto" loading="lazy" alt="物体分割抽样" src="data:image/jpeg;base64,{base64.b64encode(q.read_bytes()).decode()}">' for q in sorted((D/'reports/masks').glob('samples_*.jpg')))
 html=f"""<!doctype html><html lang="zh"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboPilot V3.7 · RoboTwin Clean</title>
 <style>body{{max-width:1080px;margin:40px auto;padding:0 18px;background:#f5f7f7;color:#163239;font:16px/1.65 system-ui}}h1{{font-size:36px}}section,details{{padding:18px 22px;background:white;margin:10px 0;border-radius:12px}}small,span,figcaption{{color:#46616b}}span{{float:right;font-size:14px}}summary{{cursor:pointer;font-weight:600}}.stats,.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}}b{{display:block;font-size:23px;color:#0a645d}}.bar{{display:flex;height:20px;margin:20px 0}}figure{{margin:12px 0;text-align:center}}svg{{border-radius:8px;width:100%;background:#edf5f4}}@media(max-width:740px){{span{{display:block;float:none}}.grid{{grid-template-columns:1fr 1fr}}}}</style>
 <small>ROBOPILOT　/　DATA QA　/　V3.7</small><h1>RoboTwin 2.0 · Clean</h1>
 <section><div class="stats">{stats}</div><div class="bar">{bars}</div><div class="stats">{table}</div>
 <p>共 {a['frames']:,} 帧，逐帧滑窗，末尾只保留有下一步动作的起点。{int(sums.guided)/len(ds):.1%} 的窗口至少有一臂获得有效引导，{int(sums.reference):,} 个含物体参考。配对表示同一臂发出两段计划。以上均为样本覆盖统计，未评测策略成功率。</p></section>
 <section><h2>处理与检查</h2><p>已对共享盘 {source['verified']:,} 个 HDF5 生成 SHA-256 清单。原生数据量 {source['bytes']/1e9:.2f} GB，VAE 缓存 {a['bytes_vae']/1e9:.2f} GB。原生与缓存对照 {a['native_cached_pairs']:,} 个窗口，按原批位置独立重编码 {a['vae_reencoded']} 个真实窗口并逐值比对，实际检查 {a['arm_checks']:,} 个单臂样本。</p>
 <p>三视角 RGB 固定为 384 × 320。OpenWAM Alpha 原生动作读取与物理投影分别处理。夹持中心沿局部 X 轴偏移 12 cm。共享版没有物体实例标注，使用接近前的 RGB、SAM2 分割与双向光流估计物体区域，只有闭爪、接触和投影共运动证据一致时才建立物体计划。遮挡、双臂近距离同时闭合或证据不足时回退到末端路径。共运动仅为二维证据，物体分割及同一性为估计值。</p></section>
 <section><h2>RoboPilot V3.7 如何使用这些示范</h2>
 <p>三视角画面经冻结的 Wan VAE 编码。文字由冻结的 umT5 编码。Motion Encoder 读取有序路径、参考掩码、实体和手臂标识，Motion Injector 向每一层的头部相机位置加入残差。RoboPilot 联合学习下一段 32 步动作、未来 RGB 和未来两个时刻的空间执行计划（SEP），三个损失权重均为 1。</p>
 <p>采样目标为 Core 25%、Transition 55%、Conflict 10%、NoGuidance 10%。Conflict 撤下有冲突的计划，保留示范动作与视频。按原有分布混合抽样，每轮允许重复或遗漏单个窗口。所有 50 项任务均进入训练池。评测应使用独立场景与种子。</p>
 <p>所有 {a['checked_vae_records']:,} 个缓存记录均通过尺寸、数值及空记录检查。把 {a['frames']:,} 帧缓存的 80 维动作还原至双臂末端姿态与夹爪，逐帧与原始 HDF5 对照。最大位置差 {round_trip['position_m']*1000:.5f} mm，最大旋转差 {round_trip['angle_deg']:.6f}°，最大夹爪开度差 {round_trip['gripper']:.2e}。这里测量的是编解码误差。</p>
 <p>输入掩码在发令时或更早取得。用末端姿态和相机内外参投影夹爪近似轮廓，在分割与传播时剔除轮廓内的深色机械臂像素。最终保留 {checks['current_segments']:,} 个物体段和 {cnt:,} 张搬运掩码。按同一排除规则复查，掩码与排除区的像素交集为零。遮挡可能导致小块可见区域或漏标，这一检查无法衡量分割准确率。</p></section>
 <details><summary>物体掩码复核图</summary><p>黄色轮廓依次为发令参考和搬运时首、中、末可用画面。按含物体段的任务分别抽取至多三段。空白区域表示样本不足。</p>{qa}</details>
 <h2>训练样本视频</h2><p>每条视频来自原始专家示范。左侧为实际输入的干净三视角画面，中央显示已下发的计划，右侧展示有参考时的第一张参考图。下方为真实未来帧与 +16、+32 的 SEP 监督。青色表示末端路径，橙色表示物体路径，黄色表示参考或未来活动位置。ON 表示至少有一个有效监督通道。线条与标识仅用于展示。每个任务按有参考帧数和引导覆盖量选择一条示例，视频不代表策略评测。</p>{clips}
 <h2>逐任务抽样</h2><p>每项优先展示发令时有物体参考的双段样本。青线为末端计划，橙线为物体计划，黄区为参考，白点是未来真实夹持中心的投影。窗口起点只显示已下发的计划，后两帧仅供核对。文字展示该示范第一条 seen 指令。图像内嵌，可离线查看。</p>
 {''.join(cards)}</html>"""
 (D/'reports/index.html').write_text(html.replace('<details>','<details open>',1))
 print('report complete',len(cards),len(html))
if __name__=='__main__':main()
