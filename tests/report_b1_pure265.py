"""Verify matched B1 training and summarize the pre-registered Train and Val probes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from b1_pure265 import CHECKPOINTS, MIXED, REFERENCE, SEEDS
from diagnose_b1_place import read, stable_lift
from vta_cf_ablation_data import save


def exposure(path, manifest, updates):
    order_file=sorted(path.glob('updates_from_*.jsonl'))
    order={}
    for log in order_file:
        for line in log.read_text().splitlines():
            row=json.loads(line)
            order[row['step']]=row
    assert sorted(order)==list(range(1,updates+1))
    n=len(manifest)
    rng=np.random.default_rng(7331)
    schedule=np.concatenate([rng.permutation(n) for _ in range(4*updates//n+1)])
    exposures=Counter()
    active=Counter()
    rollup={}
    for step in sorted(order):
        row=order[step]
        assert len(row['pairs'])==4
        for micro,rec in enumerate(row['pairs']):
            slot=4*(step-1)+micro
            pair=manifest[schedule[slot]]
            ids=tuple(pair['ids'])
            assert rec['context']==pair['context'] and rec['seed']==17001+slot
            high=rec['sigma']>=.7
            assert rec['weighted_cf']==(rec['cf'] if high else 0.)
            exposures[ids]+=1
            active[ids]+=int(high)
        if step in CHECKPOINTS:
            rollup[step]=[dict(task=p['task'],context=p['context'],ids=p['ids'],
                total=exposures[tuple(p['ids'])],active=active[tuple(p['ids'])]) for p in manifest]
    return rollup,[order[i] for i in sorted(order)]


def collect(root,step,seed,split):
    out=root/'multi/B1'/f'eval_{step:04d}'/f'seed{seed}'/split
    rows=[read(f) for f in sorted(out.glob('*/metrics.json'))]
    assert len(rows)==(6 if split=='val' else 32),(out,len(rows))
    return rows


def result(rows,step,seed,split,arm):
    wrist=[v['response'] for row in rows for v in row['wrist_flow']]
    average=lambda fn:float(np.mean([fn(r) for r in rows]))
    ratios=[r['response'] for r in rows]
    return dict(arm=arm,step=step,seed=seed,split=split,n=len(rows),success=sum(r['follow'] for r in rows),
        mean_pct=100*float(np.mean(ratios)),median_pct=100*float(np.median(ratios)),
        direction=average(lambda r:r['direction_cos']),own_a=average(lambda r:r['own_cos'][0]),
        own_b=average(lambda r:r['own_cos'][1]),external=average(lambda r:r['external']['mae']),
        wrist=average(lambda r:r['wrist']['mae']),wrist_flow=float(np.mean(wrist)) if wrist else 0.,
        pure_pct=100*average(lambda r:r['pure']['response']))


def written_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(root):
    m=read(root/'manifest.json')
    training=read(root/'train_done.json')
    done=read(root/'multi/B1/done.json')
    assert done['steps']==3000 and done['accumulation']==4
    selected=training['selected']
    counters,steps=exposure(root/'multi/B1',m['train'],3000)
    older,_=exposure(REFERENCE/'multi/B1',read(REFERENCE/'manifest.json')['train'],2000)
    save(root/'pair_exposures.json',dict(pure265=counters,old32=older[2000]))
    exp_counts=[]
    for step,counts in counters.items():
        for row in counts:
            exp_counts.append(dict(step=step,task=row['task'],context=row['context'],
                branch_a=row['ids'][0],branch_b=row['ids'][1],total=row['total'],active=row['active']))
    written_csv(root/'pair_exposures.csv',exp_counts)
    all_raw=[];aggregates=[];gates=[];closed=[]
    for source,arm,eval_steps in [(REFERENCE,'old32',[2000]),(root,'pure265',CHECKPOINTS)]:
        for step in eval_steps:
            splits=[(173,'train')]+[(s,'val') for s in (SEEDS if (source==REFERENCE or step in selected) else (173,))]
            for seed,split in splits:
                rows=collect(source,step,seed,split)
                aggregates.append(result(rows,step,seed,split,arm))
                for r in rows:
                    all_raw.append(dict(arm=arm,step=step,seed=seed,split=split,task=r['task'],context=r['context'],
                        branch_a=r['ids'][0],branch_b=r['ids'][1],follow=r['follow'],response_pct=100*r['response'],
                        direction=r['direction_cos'],own_a=r['own_cos'][0],own_b=r['own_cos'][1],
                        external=r['external']['mae'],wrist=r['wrist']['mae'],pure_pct=100*r['pure']['response'],montage=r['montage']))
        for step in ([2000] if source==REFERENCE else selected):
            success_sets=[{tuple(r['ids']) for r in collect(source,step,seed,'val') if r['follow']} for seed in SEEDS]
            simul=[]
            for ep in (14,22,43):
                if source==REFERENCE:
                    sim=read(source/'multi/B1/closed/empty'/f'sim_{ep}_empty.json')
                    path=source.parent/'b1-placement-MEDRchx6'/f'demo{ep}'/'original.json'
                    rows=read(path)['rows'][:sim['paired_horizon']+160]
                    force=max(r['peak_n'] for r in rows)
                    sim_eval=dict(demo=ep,step=step,arm=arm,grasp=bool(stable_lift(rows,.02)),place=any(r['success'] for r in rows),
                        collision=force>=5,force=force,height_cm=100*max(r['lift_m'] for r in rows),
                        min_xy_cm=100*min(float(np.linalg.norm(r['book_delta'][:2])) for r in rows),steps=len(rows),
                        first_lift=next((r['t'] for r in rows if r['lifted_bilateral']),None),panels='')
                else:
                    path=root/'closed'/f'{step:04d}'/'cfg1'/f'demo{ep}'/'metrics.json'
                    r=read(path)
                    sim_eval=dict(demo=ep,step=step,arm=arm,grasp=r['grasp'],place=r['place'],
                        collision=r['collision'],force=r['peak_force_n'],height_cm=r['peak_height_cm'],
                        min_xy_cm=r['book_min_xy_cm'],steps=r['steps'],first_lift=r['summary']['first_lift_bilateral'],
                        panels=' '.join(r['montages']))
                simul.append(sim_eval)
            closed.extend(simul)
            n=[len(r) for r in success_sets]
            grasp=sum(r['grasp'] for r in simul)
            gates.append(dict(arm=arm,step=step,following=n,common=len(set.intersection(*success_sets)),
                              grasp=grasp,place=sum(r['place'] for r in simul),collisions=sum(r['collision'] for r in simul),
                              passed=min(n)>=4 and grasp==3))
    written_csv(root/'metrics.csv',aggregates)
    written_csv(root/'pairs.csv',all_raw)
    written_csv(root/'closed.csv',closed)
    save(root/'gate.json',gates)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for key in ('fm','weighted_cf'):
        avg=[np.mean([p[key] for p in row['pairs']]) for row in steps]
        axes[0].plot(np.arange(100,len(avg)+1),np.convolve(avg,np.full(100,.01),'valid'),label=key)
    axes[0].legend()
    for mode in ('train','val'):
        A=[r for r in aggregates if (r['arm'],r['seed'],r['split'])==('pure265',173,mode)]
        for k,axis in [('median_pct',axes[1]),('pure_pct',axes[2])]:
            axis.plot([r['step'] for r in A],[r[k] for r in A],marker='o',label=mode)
    for a,label in zip(axes,('Training loss, 100-update mean','Movement response median (%)','Pure-noise response mean (%)')):
        a.set_title(label);a.grid(alpha=.2);a.set_xlabel('Optimizer updates');a.legend()
    fig.savefig(root/'curves.png',dpi=150);plt.close(fig)
    lines=['# 纯 CF B1 的 265 对扩容对照','',
           '从官方 Robot-Video 预训练视频主干独立初始化。复用旧纯 CF B1 的训练循环，每步累积 4 对 CF 梯度，8 条分支，共享每对的 σ 与 ε。专家为 0，Dropout 为 0，CFG 为 1.0。旧新两组在 2,000 步做等步数对照，3,000 步用于验证延长训练的效果。','',
           f"独立训练 3,000 次有效更新，单卡累积的优化步骤累计 {sum(r['seconds'] for r in steps)/3600:.2f} 小时，单卡峰值 {max(r['peak_gib'] for r in steps):.2f} GiB。锁定 265 个训练对、180 个 Train 初态和所有 10 个任务。Train 拟合面板使用种子 173 无放回抽取 32 对。验证使用此前锁定的 6 对和 3 个抓书初态。4 个 Test 初态保持隔离。",'',
           '新旧第 0 步的轨迹编码器、120 个 Q/V LoRA 权重张量和优化器状态逐项一致。旧 32 对全部包含在新训练池中，固定新 Train 探针与旧 32 对重叠 2 对。 [初始化核查](step0_parity.json)','', '## 曝光量与差分门控','']
    def table(head,records):
        lines.extend(['| '+' | '.join(head)+' |','| '+' | '.join('---' for _ in head)+' |'])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in records);lines.append('')
    values=[]
    for title,counts in [('旧 32 对，2,000 步',older[2000])]+[(f'265 对，{step:,} 步',x) for step,x in counters.items()]:
        ex=[r['total'] for r in counts];ac=[r['active'] for r in counts]
        values.append([title,sum(ex),sum(ac),f'{np.mean(ex):.2f} ({min(ex)}–{max(ex)})',f'{np.mean(ac):.2f} ({min(ac)}–{max(ac)})'])
    table(['节点','CF 对总抽样','差分实际激活','每对曝光均值（范围）','每对激活均值（范围）'],values)
    lines+=['激活以实际 σ≥0.7 定义，核对了每条训练日志的噪声种子、初态和差分权重。在 ≥45 次总曝光的情况下仍要单独区分实际参与差分的次数。','',
            '## 固定面板','']
    table(['组','步','面板','种子','跟随','位移均值 / 中位数 %','分叉方向余弦','各支 GT 余弦 A / B','外图 / 腕图差 /255','腕图光流','纯噪声响应 %'],
          [[r['arm'],r['step'],r['split'],r['seed'],f"{r['success']}/{r['n']}",
            f"{r['mean_pct']:.2f} / {r['median_pct']:.2f}",f"{r['direction']:.3f}",f"{r['own_a']:.3f} / {r['own_b']:.3f}",
            f"{r['external']:.2f} / {r['wrist']:.2f}",f"{r['wrist_flow']:+.3f}",f"{r['pure_pct']:.2f}"] for r in aggregates])
    lines+=['旧 Train 是当时的完整 32 对训练池，新 Train 是从新训练池预先抽取的固定子集。两者用于各自的拟合诊断。Val 为相同的六对，跟随沿用旧版合取规则。','',
            '## 闭环与门槛','']
    table(['组','步','Val','双指抓起','首次双指离桌','放入后格','碰撞','峰值 N','最高 cm','最小书 XY cm','执行步'],
          [[r['arm'],r['step'],r['demo'],r['grasp'],r['first_lift'],r['place'],r['collision'],
            f"{r['force']:.1f}",f"{r['height_cm']:.2f}",f"{r['min_xy_cm']:.2f}",r['steps']] for r in closed])
    table(['组','步','三个种子跟随','共同成功 /6','抓起 /3','放置 /3','碰撞 /3','达到门槛'],
          [[r[k] for k in ('arm','step','following','common','grasp','place','collisions','passed')] for r in gates])
    lines+=['闭环从 t=0 开始，每块 16 步，500 Hz 接触采样，截止专家时限 +160。旧日志按相同时限从原始轨迹截取。','',
            '[逐对反事实指标和拼图](pairs.csv) · [逐例闭环和拼图](closed.csv) · [曝光明细](pair_exposures.csv) · [训练曲线](curves.png) · [权重输入审计](multi/B1/latent_parity.json)']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(gates),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    main(p.parse_args().root)
