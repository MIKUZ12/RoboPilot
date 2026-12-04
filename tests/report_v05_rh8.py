"""Summarize the frozen Oracle RH16/RH8 comparison on the sealed paired Val."""
from collections import Counter
import json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from diagnose_v05_rh8 import old,base,ev
from report_v05_oracle_scheduler import aggregate,selected_failure

def read(path):
    return json.loads(path.read_text())

def wrist_observed(gen, gt):
    from visualize_vta_track_pairs import flow
    rows=[]
    for t in (4,8):
        pred=flow(gen[0,:,:,128:],t)-flow(gen[1,:,:,128:],t)
        real=flow(gt[0,:,:,128:],t)-flow(gt[1,:,:,128:],t)
        valid=np.linalg.norm(real,axis=-1)>1
        if valid.any():
            p,g=pred[valid].ravel(),real[valid].ravel()
            rows.append(dict(t=t,pixels=int(valid.sum()),cos=float(p@g/max(np.linalg.norm(p)*np.linalg.norm(g),1e-10)),response=float(p@g/max(g@g,1e-10))))
    return rows

def comparison_image(folder, prior):
    canvas=Image.new('RGB',(4*256,4*150),'#151e28')
    draw=ImageDraw.Draw(canvas)
    for j,d in enumerate([prior,folder]):
        with np.load(d/'trace.npz') as f:
            at=f['video_at']
            ids=np.linspace(0,len(at)-1,4).round().astype(int)
            for k,i in enumerate(ids):
                t=int(at[i])+8
                for n,view in enumerate(('generated','real')):
                    y=(j*2+n)*150
                    draw.text((k*256+2,y+2),f'RH{16 if j==0 else 8} {view} t={t}',fill='white')
                    canvas.paste(Image.fromarray(f[view][i,8]),(k*256,y+20))
    canvas.save(folder/'paired_visual.jpg',quality=93)

def main(out):
    sets=[]; change=[]
    for c in ev.lockfile(base):
        pair={}
        for name,d in [('RH16',old),('RH8',out)]:
            folders=[d/'val_step2000'/c['kind']/f"{c['task']}_{c['demo']}"/str(i) for i in range(2)]
            native=[read(f/'metrics.json') for f in folders]
            from unittest.mock import patch
            with patch.object(ev,'wrist_response',wrist_observed if name=='RH8' else ev.wrist_response):
                pair[name]=ev.compare(c,native)
            physical=[read(f/'scheduler_physics.json') for f in folders]
            pair[name+'_physical']=physical
            pair[name+'_failures']=[selected_failure(p,read(f/'oracle_schedule.json'),m) for f,p,m in zip(folders,physical,native)]
        for i in range(2):
            f=folders[i];prior=old/'val_step2000'/c['kind']/f.parent.name/f.name
            improved=pair['RH16_failures'][i]!=pair['RH8_failures'][i] or pair['RH16']['routes'][i]['forensics']['collision']!=pair['RH8']['routes'][i]['forensics']['collision']
            if improved or (c['kind'],c['task'],c['demo'])==('order',4,7):
                comparison_image(f,prior)
                change.append([str(f/'paired_visual.jpg'),str(f/'oracle_schedule.json')])
        sets.append(pair)
    totals={}
    for k in ('RH16','RH8'):
        totals[k]=aggregate(sets,k)
        routes=[m for x in sets for m in x[k]['routes']]
        times=[m['timings']['sec'] for m in routes]
        modeltimes=[sum(sum(b['seconds']) for b in read(Path(m['blocks']))) for m in routes]
        totals[k].update(fault_classes=dict(Counter(v for x in sets for v in x[k+'_failures'])),episode_sum_sec=sum(times),episode_mean_sec=np.mean(times),
                         compute_sum_sec=sum(modeltimes),model_mean_sec=np.mean(modeltimes))
    from datetime import datetime
    def stamp(s):
        return datetime.fromisoformat(s.replace('Z','+00:00'))
    life=(old/'lifecycle.log').read_text().splitlines()
    begin=[s.split()[0] for s in life if 'starts fixed replay' in s][-1]
    end=[s.split()[0] for s in life if 'recovered monitor exit=0' in s][-1]
    totals['RH16']['job_elapsed_sec']=(stamp(end)-stamp(begin)).total_seconds()
    totals['RH8']['job_elapsed_sec']=(stamp((out/'full_ended_utc').read_text().strip())-stamp((out/'full_started_utc').read_text().strip())).total_seconds()
    data=dict(totals=totals,cases=sets,visuals=change)
    (out/'paired.json').write_text(json.dumps(data,indent=2))
    lines=['# 冻结 V0.5 的 RH8 配对闭环','','同一 24 条锁定 Val，seed 173。仅执行步长由 16 缩短至 8，重试等待按 48 个物理步折算。两组均使用原释放区规则与相同环境成功谓词。','','[释放门控逐例审计](gate_audit.md) · [四块真实提交](rh8_smoke.json) · [完整逐路数据](paired.json)','','|指标|Oracle-16|Oracle-8|','|---|---:|---:|']
    labels=dict(success='原生任务成功 /24',order_both='双顺序双通 /6',order_flip='完整顺序翻转 /6',path_both='双路径双通 /6',order_single='顺序单路成功 /12',path_single='路径单路成功 /12',first_correct='首接触对象正确 /24',stable_lift='对象稳定抓起 /44',release='真实释放且谓词成立 /44',final_predicate='结束时对象谓词成立 /44',timeout='超时 /24',collision='明显碰撞 /24',phase_jumps='块边界越级',retry_total='退回重试次数',held_carry_mean_3d_cm='持物搬运 3D 误差 cm',held_carry_mean_2d_px='持物搬运 2D 误差 px',reanchored_blocks='重对齐块数',mean_reconnect_cm='重对齐平均起点偏差 cm',episode_sum_sec='24 条闭环累计墙钟秒',episode_mean_sec='单条闭环平均墙钟秒',compute_sum_sec='模型推理累计秒',model_mean_sec='单条模型推理平均秒',job_elapsed_sec='并行作业经过秒',fault_classes='首个未完成对象的失败类别')
    for k in totals['RH16']:
        def fmt(v):
            return f'{v:.2f}' if isinstance(v,float) else str(v)
        lines.append('|'+labels.get(k,k)+'|'+fmt(totals['RH16'][k])+'|'+fmt(totals['RH8'][k])+'|')
    lines+=['','episode_sum_sec 为含真实交互、视频解码和记录的逐例墙钟耗时之和；并行作业使其有别于全作业经过时间。compute_sum_sec 是记录的两模型推理时间之和。job_elapsed_sec 取 RH16 最后一次启动至恢复汇总退出（含并行 CPU 重放与汇总），RH8 取全量分片启动至最后分片退出（含模型装载）。两组服务器并发度不同。','','|案例|路|16→8 成功|16→8 碰撞|16→8 卡点|','|---|---:|---|---|---|']
    for x in sets:
        for i in (0,1):
            a,b=[x[k]['routes'][i] for k in ('RH16','RH8')]
            lines.append(f"|{a['kind']} {a['task']}/{a['demo']}|{i}|{int(a['success'])}→{int(b['success'])}|{int(a['forensics']['collision'])}→{int(b['forensics']['collision'])}|{x['RH16_failures'][i]} → {x['RH8_failures'][i]}|")
    for pic,sch in change:
        lines.append(f"\n[对比拼图]({Path(pic).relative_to(out)}) · [实际阶段]({Path(sch).relative_to(out)})")
    (out/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
