"""One offline training receipt for the finished run, with direct links to its records."""
from .confirm import D,R,read,save,location
import json,statistics as stats,datetime as dt,math
from pathlib import Path
from html import escape

def plot(points,field,label,color):
    vals=[v[field] for v in points]
    times=[v['step'] for v in points]
    mx=max(vals)*1.065
    lo=0
    y=lambda m:164-145*(m-lo)/(mx-lo)
    x=lambda t:57+444*t/times[-1]
    curve=' '.join(f'{x(t):.1f},{y(v):.1f}' for t,v in zip(times,vals))
    trend=[stats.median(vals[max(0,i-4):i+1]) for i in range(len(vals))]
    mid=' '.join(f'{x(t):.1f},{y(v):.1f}' for t,v in zip(times,trend))
    ticks=[(mx-lo)*i/3+lo for i in range(4)]
    lines=''.join(f'<path d="M57 {y(v)} H501" stroke="#dbe3e9"/><text x="51" text-anchor="end" y="{y(v)+4}">{v:.3g}</text>' for v in ticks)
    axis=''.join(f'<text x="{x(t)}" y="184" text-anchor="middle">{t}</text>' for t in [0]+[a['step'] for a in points if a['step']==times[-1]]+[times[-1]//4,times[-1]//2,3*times[-1]//4])
    return f'<section><h3>{label}</h3><svg viewBox="0 0 536 195">{lines}{axis}<polyline points="{curve}" fill="none" stroke="{color}" opacity=".4" stroke-width="1.45"/><polyline points="{mid}" fill="none" stroke-width="2.5" stroke="{color}"/></svg></section>'

def main():
    root=location()
    info=read(R/'startup.json')
    meta=read(root/'run.json')
    ck=read(R/'weights.json')
    smoke=read(R/'reload.json')
    dataset=read(R/'summary.json')
    items=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
    data=[a for a in items if 'loss' in a]
    assert items[-1]['event']=='finished' and data[-1]['step']==info['updates']
    keys=[('loss','总损失','#095a62'),('loss_video','RGB 视频','#227a89'),('loss_action','双臂动作','#ad5f29'),('loss_sep','空间执行计划 SEP','#6452ab')]
    assert all(math.isfinite(r[k]) for r in data for k,_,_ in keys)
    assert all(abs(q['loss']-q['loss_video']-q['loss_action']-q['loss_sep'])<max(1.,q['loss'])*1e-5 for q in data)
    times=[r['seconds_per_step'] for r in data if r['step']>=20]
    start=items[0]['time_utc'];end=items[-1]['time_utc']
    comparisons={}
    for key,label,_ in keys:
        a=[q[key] for q in data if 20<=q['step']<=200]
        b=[q[key] for q in data if q['step']>info['updates']-200]
        comparisons[label]=[stats.mean(a),stats.mean(b),data[-1][key]]
    n=info['updates']*info['global_batch']
    receipt=dict(job=root.parent.name,model=info['model'],device=info['device'],world=info['ranks'],
        steps=info['updates'],epochs=meta['config']['training']['epochs'],batch=info['global_batch'],sample_draws=n,
        trainable=info['trainable'],prefix_text=info['text_prefix'],sampled_logs=len(data),
        hours=(end-start)/3600,step_s_median=stats.median(times),peak_gib_rank0=max(x['peak_gib'] for x in data),
        train_loss_comparison=comparisons,steps_saved=[q['step'] for q in items if q.get('event')=='checkpoint'],
        weights=ck,reload=smoke)
    save(R/'training_summary.json',receipt)
    rows=''.join(f'<tr><td>{label}</td>'+''.join(f'<td>{v:.5f}</td>' for v in vec)+'</tr>' for label,vec in comparisons.items())
    plots=''.join(plot(data,*args) for args in keys)
    stats_cards=''.join(f'<div><b>{v}</b>{k}</div>' for v,k in [(f"{info['updates']:,}",'实际更新'),(str(receipt['epochs']),'训练轮数'),(f"{info['global_batch']:,}",'全局 batch'),(f"{receipt['hours']:.2f} h",'训练端计时'),(f"{receipt['peak_gib_rank0']:.2f} GiB",'主卡峰值显存')])
    text='''<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboPilot V3.7 · RoboTwin 训练</title>
<style>body{margin:40px auto;background:#f2f6f6;color:#152f3b;max-width:1100px;font:16px/1.7 system-ui;padding:0 16px}small,a{color:#156471}h1{font-size:36px;line-height:1.2}h2{font-size:24px}h3{margin:0}section{border-radius:13px;background:white;padding:18px 22px;margin:8px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:10px}.band{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:14px}b{display:block;font-size:23px;color:#126d67}table{width:100%;border-collapse:collapse;text-align:right}th,td{border-bottom:1px solid #dde6e9;padding:6px}th:first-child,td:first-child{text-align:left}svg{width:100%;font-size:12px;fill:#4c606b}code{overflow-wrap:anywhere;color:#174c59}@media(max-width:560px){.grid{grid-template-columns:1fr}th,td{padding:5px;font-size:12px}}</style>'''
    text+=f'''<small>ROBOPILOT / V3.7 / {info['job']}</small><h1>RoboTwin Clean 联合训练</h1>
<section><div class="band">{stats_cards}</div><p>模型从 OpenWAM_alpha step 154000 初始化，在 {info['ranks']} 张 {info['device']} 上完成 {n:,} 次窗口采样。原始训练集含 50 个任务、2,500 条示范、{dataset['windows']:,} 个可用窗口。使用 V3.7 的分桶采样，抽到的窗口可重复。训练覆盖全部 Clean 示范，没有独立验证划分。以下是训练集上的优化记录，部署成功率仍须用独立场景评估。</p><a href="index.html">查看 50 个任务和 4 段内嵌示范视频</a></section>
<h2>训练曲线</h2><p>横轴为优化器更新步数，浅色表示日志记录值，深色表示最近 5 个记录点的中位数。前三步逐步记录，之后每 20 步记录一次。</p><div class="grid">{plots}</div>
<section><table><thead><tr><th>损失</th><th>第 20–200 步均值</th><th>末 200 步均值</th><th>最后一次</th></tr></thead><tbody>{rows}</tbody></table>
<p>两个区间各取 10 个日志点，未把两组均值视为测试成绩。视频、动作与 SEP 等权相加。三个训练分支学习率为主干 1e−4、Motion Injector 5e−4、SEP 投影 2e−4。冻结 VAE 和文本编码器。采用 {'前缀加速' if info['text_prefix'] else '完整的原生'} 文本编码路径。</p></section>
<h2>权重与验收</h2><section><p>模型含 {info['trainable']:,} 个可训练参数，在 {info['layers']} 层视频模块中注入 Motion Encoder 产生的空间条件。启动时检查了参数变化、梯度和冻结状态。日志记录了 {len(receipt['steps_saved'])} 次保存，按项目约定滚动保留。训练端计时包含模型加载、保存和发布，未计排队与数据预处理。每步用时中位数为 {receipt['step_s_median']:.2f} 秒。</p>
<p>已从 TOS 回读并校验 SHA-256。重新加载后，使用训练示范 {escape(smoke['uid'])} 的第 {smoke['t']} 帧和对应条件独立去噪 {smoke['steps']} 步，生成了动作、视频潜变量及 SEP 并还原为 32 × 16 双臂命令，输出均为有限值。这一步未进行仿真。</p>
<p>最终权重<br><code>{ck['weight']}</code></p><p>云端备份<br><code>{ck['uri']}</code></p><p>SHA-256<br><code>{ck['sha256']}</code></p><p><a href="startup.json">启动检查</a> · <a href="train_plan.json">采样计划</a> · <a href="reload.json">加载检查</a> · <a href="training_summary.json">机器可读结果</a></p></section></html>'''
    (R/'training.html').write_text(text)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('weights','reload')},ensure_ascii=False))

if __name__=='__main__':main()
