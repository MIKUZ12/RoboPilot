"""Embed diagnostics and all selected strips into one offline HTML."""
from pathlib import Path
import pandas as pd,base64,json,html
D=Path(__file__).resolve().parent/'physical/reports/scan'
by=pd.read_csv(D/'by_task.csv')
s=json.loads((D/'audit.json').read_text())
entries=[]
for f,label in [('candidate_review','重新切分通过'),('track_review','旧轨迹待核'),('shared_distance','共享物体距离提示')]:
 for r in pd.read_csv(D/(f+'.csv')).itertuples():
  if f=='candidate_review':
   note=f'原 EEF {r.eef} 步 · OBJ {r.obj} 步 · 无条件 {r.off} 步 · {r.proxy}'
  else:
   note=f'相对跳变 {r.rel_jump:.1f} px · 中位距离 {r.median_dist:.1f} px · 有效点 {r.valid_frac:.0%}'
  entries.append(dict(task=r.task,ep=int(r.uid[-7:]),arm=r.arm,a=r.lo,b=r.hi,kind=label,note=note,
             jpeg=base64.b64encode((D/r.image).read_bytes()).decode()))
entries.sort(key=lambda r:(0 if (r['task'],r['ep']) in [('fasten_screws',91),('pack_objects_into_box',43),('hang_mugs',79),('build_tower',0),('play_stacking_toy',17)] else 1))
doc="""<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>RoboPilot V3.6 ｜ 物理引导全量复核</title>
<style>
*{box-sizing:border-box}body{background:#101923;color:#eaf3fe;font:16px/1.7 system-ui;margin:28px auto;width:min(95%,1110px)}h1{line-height:1.3}h2,b,a{color:#8bedcc}strong{color:#ffc880}a,button,select{cursor:pointer}button,select{background:#22354b;color:white;border:1px solid #44617d;padding:8px;border-radius:6px;font-size:15px}select{max-width:100%}small{color:#bcd0e3}article{margin-top:24px;padding:12px;border-top:1px solid #46627a}img{width:100%;max-width:960px;display:block;margin:10px auto}table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}thead{position:sticky;top:0;background:#22354b}td,th{padding:6px;border-bottom:1px solid #334960;white-space:nowrap}th:first-child,td:first-child{text-align:left}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}#cards{min-height:30vh}tr:hover{background:#1e3044}p{max-width:950px}
</style>
<h1>RoboPilot V3.6 · 物理引导全量复核</h1>
<p>35 个任务 · 3,500 条示范 · 1,856,102 个原生窗口　<a href="#tasks">任务统计</a>　<a href="#cases">案例复核</a></p>
<p>索引、固定计划和发令参考检查通过。495 条夹持代理可由实测位姿和记录的偏移重建。<strong>57 段</strong>重新按实测抓持切分后通过代理检查，<strong>255 条</strong>旧物体计划存在跳变、距离、共运动或可见率疑点。这里的数字是待复核线索，不能解释为真值错误率。</p>
<details><summary>筛查口径和局限</summary>
<p>按臂扫描闭爪周期，中位开度上下 0.05 范围内取稳定段，要求真实位移、可用投影和至少 8 个头相机像素的运动。共运动筛查结合来源手臂、唯一候选、至少 5 帧近距离观测、分布在前后两端的观测和方向一致性。推、敲、按或布料任务也可能满足这些数值条件，不能由此认定抓持。</p>
<p>在 26 个夹持代理适用任务中，6,023 段存在 EEF 运动，按新的起止帧用原算法重试，57 段通过。重新切分可能改变物理单元和意图边界，仍需单独核对。对象相对手臂的逐帧位移跳变超过 22 像素、中位距离超过 78 像素、至少 5 步中共运动比例低于 35% 用作提醒。另在全部任务检查物体段有效点比例低于 85%。207 条两臂同实例且仅距离偏大的计划单列。这个页面包含所有筛出片段的三帧截面，未逐帧人工判定。</p></details>
<h2 id="cases">按任务复核</h2>
<p>橙色十字为 TCP，绿色轮廓为该帧分割，白圈为原物体计划的轨迹点。重新切分通过的案例只展示原有观测和已发指令。上方字段是当时的模型条件，EEF+OBJ 表示同时下发的完整双段计划。跳变对照优先展示跳变前后两帧，请留意帧号。</p>
<nav><select id="task"><option value="">全部任务</option></select><select id="kind"><option value="">全部提示</option><option>重新切分通过</option><option>旧轨迹待核</option><option>共享物体距离提示</option></select><button id="prev">上一页</button><button id="next">下一页</button><span id="count"></span></nav><div id="cards"></div>
<h2 id="tasks">35 项任务</h2><p>前三个数字列按窗口去重。共运动、OBJ、EEF、无条件四列按臂的运动步统计，只看共运动筛查命中的区间，双臂可分别计数。待核旧计划按臂统计，可能有多个窗口复用同一计划。点击任务名称查看对应图像。</p>
<div style="overflow:auto;max-height:76vh"><table><thead><tr><th>任务</th><th>窗口</th><th>有引导</th><th>含物体</th><th>共运动</th><th>OBJ</th><th>EEF</th><th>无条件</th><th>重试通过段</th><th>待核旧计划</th><th>共享距离</th></tr></thead><tbody>"""
for r in by.itertuples():
 doc+=f'<tr><td><a href="#cases" data-task="{r.task}">{r.task}</a></td>'+''.join(f'<td>{v:,}</td>' for v in [r.windows,r.guidance,r.obj_windows,r.co_motion,r.object,r.eef,r.no_plan,r.candidate,r.inspect_plans,r.shared_distance])+'</tr>'
doc+='</tbody></table></div><p><a href="#">回到页首</a></p><script>const data='+json.dumps(entries,ensure_ascii=False)+';'
doc+="""
const el=id=>document.getElementById(id), task=el('task'), kind=el('kind');let page=0;
function show(){
 const list=data.filter(r=>(!task.value||r.task===task.value)&&(!kind.value||r.kind===kind.value));
 el('cards').replaceChildren();el('count').textContent=list.length?('共 '+list.length+' 条 · 第 '+(page+1)+' / '+Math.ceil(list.length/6)+' 页'):'该筛选下没有提示';
 el('prev').disabled=page===0;el('next').disabled=page*6+6>=list.length;
 for(const r of list.slice(page*6,page*6+6)){
  const card=document.createElement('article'), title=document.createElement('b'), p=document.createElement('div'), im=new Image();
  title.textContent=r.task+' · Episode '+r.ep+' · '+r.arm+' · '+r.a+'–'+r.b;
  p.textContent=r.kind+' ｜ '+r.note;im.src='data:image/jpeg;base64,'+r.jpeg;card.append(title,p,im);el('cards').append(card)
 }
}
function reset(){page=0;show()}
for(const a of document.querySelectorAll('[data-task]')){task.add(new Option(a.dataset.task,a.dataset.task));a.onclick=()=>{task.value=a.dataset.task;kind.value='';reset()}}
task.onchange=kind.onchange=reset;el('prev').onclick=()=>{page--;show()};el('next').onclick=()=>{page++;show()};show()
</script></html>"""
(D/'index.html').write_text(doc)
print(len(entries),len(doc))
