"""Validate matched B1 exposure and report the encoder-capacity decision."""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from b1_mlp265 import PURE, STEPS
from b1_pure265 import REFERENCE, SEEDS
from diagnose_b1_place import read
import report_b1_pure265 as reference_report


def with_telemetry(rows, info, updates):
    for field, fn in (
        ('token_norm',lambda r: np.mean(r['pure']['token_norm'])),
        ('token_delta',lambda r: r['pure']['token_delta']),
    ):
        info[field]=float(np.mean([fn(r) for r in rows]))
    if updates:
        end=info['step']
        info['encoder_grad_pre_clip_mean100']=float(np.mean([r['grad_encoder'] for r in updates[end-100:end]]))
    else:
        info['encoder_grad_pre_clip_mean100']=None
    return info


def eval_rows(root,step,seed,split):
    return reference_report.collect(root,step,seed,split)


def analyze(root):
    train_done=read(root/'train_done.json')
    protocol=read(root/'protocol.json')
    manifest=read(root/'manifest.json')
    startup=read(root/'startup.json')
    assert manifest==read(PURE/'manifest.json')
    assert read(root/'multi/B1/done.json')['steps']==2000
    assert read(root/'multi/B1/done.json')['accumulation']==4
    assert startup['zero_init']['max_abs_latent']==startup['zero_init']['max_abs_action']==0
    with patch.object(reference_report,'CHECKPOINTS',STEPS):
        ex,logs=reference_report.exposure(root/'multi/B1',manifest['train'],2000)
        ex0,reference_updates=reference_report.exposure(PURE/'multi/B1',manifest['train'],3000)
    fields=('context','seed','sigma')
    for a,b in zip(logs,reference_updates[:2000],strict=True):
        assert a['step']==b['step']
        assert [[row[k] for k in fields] for row in a['pairs']]==[[row[k] for k in fields] for row in b['pairs']]
    assert ex==ex0
    exposures=[dict(step=step,task=r['task'],context=r['context'],branch_a=r['ids'][0],branch_b=r['ids'][1],total=r['total'],active=r['active'])
               for step,rs in ex.items() for r in rs]
    reference_report.written_csv(root/'pair_exposures.csv',exposures)
    with patch.object(reference_report,'CHECKPOINTS',(2000,3000)):
        _,logs_old=reference_report.exposure(REFERENCE/'multi/B1',read(REFERENCE/'manifest.json')['train'],2000)
    aggregates=[]
    pairs=[]
    settings=((REFERENCE,'old32',(2000,),logs_old),(PURE,'pure265',(2000,3000),reference_updates),(root,'mlp265',STEPS,logs))
    for path,arm,steps,updates in settings:
        final_seeds=SEEDS if arm!='mlp265' else None
        for step in steps:
            seeds=final_seeds or (SEEDS if step in train_done['selected'] else (173,))
            for split,seed in [('train',173)]+[('val',s) for s in seeds]:
                rows=eval_rows(path,step,seed,split)
                rec=reference_report.result(rows,step,seed,split,arm)
                aggregates.append(with_telemetry(rows,rec,updates))
                for r in rows:
                    pairs.append(dict(arm=arm,step=step,seed=seed,split=split,task=r['task'],context=r['context'],
                        a=r['ids'][0],b=r['ids'][1],follow=r['follow'],movement_pct=100*r['response'],
                        direction=r['direction_cos'],own_a=r['own_cos'][0],own_b=r['own_cos'][1],
                        external=r['external']['mae'],wrist=r['wrist']['mae'],
                        wrist_flow=float(np.mean([v['response'] for v in r['wrist_flow']])) if r['wrist_flow'] else 0.,
                        pure_pct=100*r['pure']['response'],token_a=r['pure']['token_norm'][0],
                        token_b=r['pure']['token_norm'][1],token_delta=r['pure']['token_delta'],montage=r['montage']))
    reference_report.written_csv(root/'metrics.csv',aggregates)
    reference_report.written_csv(root/'pairs.csv',pairs)
    with (PURE/'closed.csv').open() as f:
        closed=list(csv.DictReader(f))
    gates=[]
    for step in train_done['selected']:
        picked=[eval_rows(root,step,s,'val') for s in SEEDS]
        follows=[{tuple(r['ids']) for r in rows if r['follow']} for rows in picked]
        train_success=sum(r['follow'] for r in eval_rows(root,step,173,'train'))
        new=[]
        for demo in (14,22,43):
            r=read(root/'closed'/f'{step:04d}'/'cfg1'/f'demo{demo}'/'metrics.json')
            new.append(dict(demo=demo,step=step,arm='mlp265',grasp=r['grasp'],place=r['place'],collision=r['collision'],
                force=r['peak_force_n'],height_cm=r['peak_height_cm'],min_xy_cm=r['book_min_xy_cm'],steps=r['steps'],
                first_lift=r['summary']['first_lift_bilateral'],panels=' '.join(r['montages'])))
        closed.extend(new)
        grasp=sum(r['grasp'] for r in new)
        counts=[len(x) for x in follows]
        gates.append(dict(step=step,train=train_success,following=counts,common=len(set.intersection(*follows)),
            grasp=grasp,place=sum(r['place'] for r in new),collisions=sum(r['collision'] for r in new),
            go=train_success>=16 and min(counts)>=4 and grasp>=2))
    reference_report.written_csv(root/'closed.csv',closed)
    (root/'gate.json').write_text(json.dumps(gates,indent=2)+'\n')
    final=next(r for r in gates if r['step']==2000)
    decision='Go' if final['go'] else 'No-Go'
    if final['go']:
        capacity_line='主门槛同时满足，支持轨迹编码器容量是前一版的可干预瓶颈。'
    elif final['train']>=16 and min(final['following'])>=4:
        capacity_line='编码器升级提高了拟合和未见初态跟随。双指抓起仍未达到闭环放行门槛。'
    else:
        capacity_line='当前预算下的拟合或未见初态跟随未达到放行门槛。'
    lines=['# 265 对纯 CF 的可学习轨迹编码器容量对照','',
           f"**{decision}。** 2,000 步 Train 跟随 {final['train']}/32，三种子 Val 跟随 {final['following']}，"
           f"共同成功 {final['common']}/6，闭环抓起 {final['grasp']}/3、放置 {final['place']}/3。{capacity_line}",'',
           '## 控制与启动核查','',
           f"轨迹编码器使用 36 → 512 → 512 → 4,096 的可学习层，含 SiLU、首层后 LayerNorm 与末层严格零初始化，共 {protocol['encoder_parameters']:,} 参数。固定随机正交基移除。"
           '学习率沿用旧编码器 1e-4，视频 Q/V LoRA 为 3e-5，零 warmup，AdamW weight decay 0.01，梯度范数裁剪 1。'
           '每步 4 对 CF，8 条分支，专家和 Dropout 均为 0。B1 使用 σ≥0.7 的等权差分。CFG 始终为 1。','',
           f"Math SDPA 确定性检查的生成双视角 latent 和冻结 A 动作最大差均为 0。第一反传输出层范数 "
           f"{startup['step0_backward']['output_pre_clip']:.5f}，隐藏层范数均为 0，符合零输出矩阵链式法则。"
           '独立副本更新一次后的第二次反传，隐藏层、末层与全部 30 层的 Q/V LoRA 梯度均非零且有限。正式运行使用重新初始化的模型和空优化器。','',
           f"同一 manifest、8,000 个采样槽、噪声种子和实际 σ 逐项匹配。激活差分 {sum(x['active'] for x in ex[2000]):,} 次，"
           f"平均每对 {np.mean([x['active'] for x in ex[2000]]):.2f} 次。实测优化步骤累计 {sum(x['seconds'] for x in logs)/3600:.2f} 小时。"
           f"峰值训练分配 {max(x['peak_gib'] for x in logs):.2f} GiB。 仅使用 Train 和锁定 Val；4 个隔离 Test 初态无执行。",'']
    def table(header,rows):
        lines.extend(['| '+' | '.join(header)+' |','| '+' | '.join('---' for _ in header)+' |'])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
        lines.append('')
    lines+=['## 轨迹响应与容量诊断','']
    table(['组','步数','面板','种子','跟随','位移均值/中位数 %','方向余弦','自身 GT A/B','外图/腕图差 /255','腕图光流','纯噪声 %','Token 范数/差分范数','编码器梯度范数（近100步均值）'],
        [[r['arm'],r['step'],r['split'],r['seed'],f"{r['success']}/{r['n']}",
          f"{r['mean_pct']:.2f}/{r['median_pct']:.2f}",f"{r['direction']:.3f}",
          f"{r['own_a']:.3f}/{r['own_b']:.3f}",f"{r['external']:.2f}/{r['wrist']:.2f}",f"{r['wrist_flow']:+.3f}",
          f"{r['pure_pct']:.2f}",f"{r['token_norm']:.3f}/{r['token_delta']:.3f}",f"{r['encoder_grad_pre_clip_mean100']:.5f}"] for r in aggregates])
    lines+=['## 同时限完整闭环','']
    table(['组','步数','Val','抓起','放置','碰撞','峰值 N','抬升 cm','最小书 XY cm','仿真步'],
          [[r[k] for k in ('arm','step','demo','grasp','place','collision')]+[f"{float(r[k]):.2f}" for k in ('force','height_cm','min_xy_cm')]+[r['steps']] for r in closed])
    lines+=['模拟从 t=0 开始，每块 16 控制步，500 Hz 重放接触，时间上限为专家时限 +160。旧 32 对和 pure265 闭环均按相同时限。'
        f"主种子监控最佳节点为 {train_done['best']}，额外完整评估节点为 {train_done['selected']}。",'',
        '[逐对指标与拼图](pairs.csv) · [闭环日志与拼图索引](closed.csv) · [逐对实际曝光](pair_exposures.csv) · [启动自检](startup.json)']
    (root/'report.md').write_text('\n'.join(lines).replace('；','。')+'\n')
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    chosen=[r for r in aggregates if r['arm']=='mlp265' and r['seed']==173]
    for split in ('train','val'):
        a=[r for r in chosen if r['split']==split]
        for k,ax in zip(('median_pct','pure_pct','token_norm'),axes):
            ax.plot([r['step'] for r in a],[r[k] for r in a],marker='o',label=split)
    for k,ax in zip(('Median movement response (%)','Pure-noise response (%)','Mean output token norm'),axes):
        ax.set_title(k);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2);ax.legend()
    fig.savefig(root/'curves.png',dpi=150)
    plt.close(fig)
    print(json.dumps(gates),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    analyze(ap.parse_args().root)
