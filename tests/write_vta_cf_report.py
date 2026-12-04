"""Write the Phase 1.4 evidence tables from the per-pair evaluation export."""
import csv
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np

def report(root):
    table=lambda n:list(csv.DictReader((root/f'{n}.csv').open()))
    curves=table('curve_summary');paired=table('per_pair');run=table('resources');closure=table('closed')
    manifest=json.loads((root/'manifest.json').read_text())
    robot=(root/'release_integrity.log').is_file()
    gate={} if robot else json.loads((root/'gate.json').read_text())
    lines=['# 轨迹条件能否改变同初态下的未来运动？','',
        '本实验以同初态反事实轨迹能否驱动两支不同的真实运动为研究问题。所有视频均交付同一冻结动作解码器，主推理种子为 173，关键权重补测 271 和 409。模型预测的 16 步平移动作先按时间求和。位移响应为两支预测位移差在真实位移差上的投影，除以真实位移差的模长；表中以百分比表示，保留负值与超过 100% 的值。','',
        '## 设计与样本','',
        '三组复用官方 VTA、空文本、2,768 参数轨迹编码器、固定 48→4096 投影与 30 层视频 Q/V rank-16 LoRA。B0 训练原始未来双视角视频流匹配，B1 在实际 σ≥0.7 时增加等权反事实 flow 差分，B2 在同一门限下用真实运动区域加权替代均匀差分。各视角分别用跨分支 RGB 差和相邻帧差的并集构图，膨胀、平滑后映射到四个连续物理帧一组的 latent，综合权重逐视角归一到均值 1。运动权重只参与损失。','',
        f"单对复用 Task 6 / 3343 的 43034 与 47799。多对从官方底座独立初始化，覆盖 {len(manifest['train'])} 个 Train 初态、{len(set(p['parent'] for p in manifest['train']))} 条父轨迹、{len(set(p['task'] for p in manifest['train']))} 个任务。锁定 Val 6 对与三条抓书演示。Train 筛选使用真实双视角的冻结 A 通过历史跟随规则，候选被拒绝 {len(manifest['rejected'])} 对。因此结果描述可辨识的分叉样本。",'',
        '成功跟随要求差分方向余弦至少 0.5、响应至少 25%，且两支各自更接近自己的真实方向。纯噪声探针固定当前观测、整个未来输入、干净副本、噪声和时间步，只交换轨迹。报告的余弦在零向量时按历史实现记 0。','']
    if robot:
        lines[0]='# 机器人视频预训练底座的反事实运动学习'
        lines[4:4]=['**结论。** 新底座的普通 FM 在种子 173 的六对未见 Val 初态上成功 0/6，高噪声均匀差分达到 4/6，运动加权差分为 2/6。三条抓书 Val 闭环上，差分两组均 3/3 抓起、0/3 放置，均有两条发生碰撞。采用 B1 作为后续对照最有依据，当前结果不足以直接启动全量训练。','']
        lines=[line.replace('三组复用官方 VTA、','三组均从官方机器人视频预训练权重独立初始化，复用') for line in lines]
        lines+=['[新旧初始化单对报告与权重审计](single_pair_report.md) · [加载的逐键映射](single/B0/load.json)','']
    def heading(s):lines.extend(['## '+s,''])
    def grid(header,matrix):
        lines.extend(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |'])
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in matrix);lines.append('')
    def val(x,key,places=2):
        v=x.get(key)
        return f'{float(v):.{places}f}' if v not in ('',None) else '—'
    def count(x):return f"{x['following']}/{x['pairs']}"
    def one(phase,step,seed,sp):
        return [r for r in curves if (r['phase'],int(r['step']),int(r['seed']),r['split'])==(phase,step,seed,sp)]
    heading('单对的学习曲线')
    grid(['组','更新步','固定 FM','均匀差分','运动差分','响应 %','差分余弦','预测两支余弦','各支对真值余弦 A / B','外图 / 腕图差（/255）','纯噪声响应 %'],
        [[r['arm'],s,val(r,'fm_mean',4),val(r,'cf_mean',4),val(r,'motion_cf_mean',4),val(r,'response_mean'),val(r,'delta_cos_mean',3),val(r,'between_mean',3),
          val(r,'own_a_mean',3)+' / '+val(r,'own_b_mean',3),val(r,'ext_mean')+' / '+val(r,'wrist_mean'),val(r,'pure_response_mean')]
         for s in (0,100,150,250,500) for r in one('single',s,173,'train')])
    if not robot:
        lines+=['历史 B（150 步）一致性核对的绝对差如下。','',str(gate['B0_150_reproduction_absolute_difference']),'']
    lines+=['[单对训练曲线](single_curves.png) · [500 步双视角拼图](single_train_comparison.jpg)','']
    heading('32 对训练与未见初态')
    grid(['组','更新步','面板','对数','响应均值 / 中位数 %','差分余弦','跟随成功','各支对真值余弦 A / B','外图 / 腕图差（/255）','纯噪声响应 %'],
        [[r['arm'],s,sp,r['pairs'],val(r,'response_mean')+' / '+val(r,'response_median'),val(r,'delta_cos_mean',3),count(r),
          val(r,'own_a_mean',3)+' / '+val(r,'own_b_mean',3),val(r,'ext_mean')+' / '+val(r,'wrist_mean'),val(r,'pure_response_mean')]
         for s in (0,500,1000,1500,2000) for sp in ('train','val') for r in one('multi',s,173,sp)])
    heading('固定种子复测')
    grid(['阶段 / 面板','组','种子','响应均值 %','中位数 %','跟随成功','反向分支自身余弦（单对）'],
        [[ph+' / '+sp,r['arm'],seed,val(r,'response_mean'),val(r,'response_median'),count(r),val(r,'own_b_mean',3) if ph=='single' else '—']
         for ph,s,sp in [('single',150,'train'),('single',500,'train'),('multi',2000,'train'),('multi',2000,'val')]
         for seed in (173,271,409) for r in one(ph,s,seed,sp)])
    heading('最终逐对 Val 与仿真')
    grid(['组','任务','初态','位移响应 %','差分余弦','各支对真值余弦 A / B','跟随','外图 / 腕图差（/255）','腕部光流投影','纯噪声响应 %'],
        [[r['arm'],r['task'],r['context'],val(r,'response'),val(r,'delta_cos',3),val(r,'own_a',3)+' / '+val(r,'own_b',3),r['follow'],
          val(r,'ext')+' / '+val(r,'wrist'),val(r,'wrist_flow_response',3),val(r,'pure_response')]
         for r in paired if (r['phase'],r['step'],r['split'],r['seed'])==('multi','2000','val','173')])
    grid(['组','Val 演示','双指抓起','放入后格','明显碰撞','完成或截止步','提升 cm'],
        [[r['arm'],r['demo'],r['grasp'],r['place'],r['collision'],r['steps'],val(r,'height_cm')] for r in closure])
    lines+=['历史空串基线在 Val 14/22/43 分别于 347/185/203 步完成，均抓起、放置且无明显碰撞。当前常规闭环观察样本数为每组 3 条。','']
    heading('梯度、预算与材料')
    lines+=['梯度在裁剪前统计。每个更新保存编码器与 LoRA 的合成梯度范数，每个 micro-batch 保存差分项在两支 flow 输出上的合并梯度范数。每 100 次更新及单对特定检查点另记录经过实际反传并按累积步数缩放的 FM 与差分参数梯度。分项范数不具有简单的加法关系。固定损失评测在单对使用相同八个噪声抽样，在多对使用两个。','']
    grid(['阶段','组','优化器更新','每更新分支数','训练分钟','训练峰值 GiB（Producer）','单块端到端秒（固定面板）'],
        [[r['phase'],r['arm'],r['updates'],r['batch'],val(r,'train_minutes',1),val(r,'peak_train_gib',1),
          val(next(x for x in one(r['phase'],int(r['updates']),173,'train') if x['arm']==r['arm']),'block_s_median')] for r in run])
    for p,title in [('multi_curves.png','32 对训练曲线'),('multi_val_comparison.jpg','六对 Val 双视角总图'),('manifest.json','入选与排除清单、逐对真实视频 Oracle'),('inputs','输入轨迹及两相机运动权重图'),
        ('updates.csv','逐更新损失与梯度'),('per_pair.csv','逐对、逐种子、双视角原图路径及纯噪声指标'),('curve_summary.csv','各指标均值与中位数'),('paired_differences.csv','按初态配对的响应差及探索性 bootstrap 区间'),('single','单对独立 checkpoint 及评测'),('multi','32 对独立 checkpoint、逐块闭环及接触记录')]:
        lines+=['- ['+title+']('+p+')']
    lines+=['','该实验评估已见 Train 分叉的拟合、六个未见 Val 初态和三个常规 Val 抓书闭环。每种训练目标使用一次配对优化随机序列，多推理种子只度量采样稳定性。跨种子与跨视频帧均不视作独立训练重复。']
    if robot:
        lines+=['','## 讨论与下一步','',
            '单对补测的连续八个噪声种子上，新 B1 与 B2 分别有 7/8、8/8 成功，旧底座两组均为 0/8；预设主种子 173 在新底座单对终点仍失败。单对效果具有明显的采样依赖。在 32 对训练后，新 B1 在 173、271、409 的 Val 跟随为 4/6、4/6、3/6。六对 Val 中每一对的主种子位移响应都高于 B0。B2 为 2/6、2/6、3/6，本实验没有给出运动区域加权的额外增益。旧底座的 32 对阶段停在第 0 步，不能估计两个底座在 2,000 步的因果差值。','',
            '主种子下，B1 的外图夹爪区和腕图像素差分别为 27.62、17.70（/255），B2 为 24.93、15.23；腕部光流的有符号投影响应按初态平均分别为 −0.020、−0.089，弱于像素差所呈现的变化。冻结 A 的动作跟随改善，腕图几何同步仍有待单独验证。','',
            '三组、三条闭环均走到 800 步上限。B1、B2 在演示 22、43 的明显碰撞都涉及夹爪手部与收纳架，演示 14 无明显碰撞但也未放置。下一步保留 B1，优先从已有日志分解提起、移向后格和释放三个阶段，并对同初态的专家未来与生成未来进行配对接管，定位放置失败。该诊断可在 Val 完成。','',
            '## 权重留存','',
            '保留新底座各组的单对 0/150/250/500 步、32 对 0/500/1000/1500/2000 步权重，及全部旧底座初始化对照。清理了新底座三份 100 步中间权重，释放 215,226,327 字节；其评测数据与拼图保留。[清理记录](cleanup.json)']
    with (root/'report.md').open('x') as f:f.write('\n'.join(lines)+'\n')

if __name__=='__main__':report(Path(sys.argv[1]))
