"""Check the release gate and report locked Val results with per-pair evidence."""
from collections import Counter
import csv
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from diagnose_b1_place import SOURCE, read, stable_lift
from eval_b1_mixed import checkpoints
from vta_cf_ablation_data import save


def train_draws(root, final):
    stages=Counter()
    book=Counter()
    tasks=Counter()
    seen=set()
    seen_cf=set()
    totals=Counter()
    totals_loss={}
    for rank in range(4):
        by_step={}
        for path in sorted(root.glob(f'updates_rank{rank}_*.jsonl')):
            for line in path.read_text().splitlines():
                x=json.loads(line)
                if x['step']<=final:
                    by_step[x['step']]=x
        assert sorted(by_step)==list(range(1,final+1))
        for step,r in sorted(by_step.items()):
            loss=totals_loss.setdefault(step,dict(cf_fm=[],expert_fm=[],cf=[],elapsed=[]))
            for x in r['rows']:
                source=x['source']
                totals[source]+=1
                totals['drop_'+source]+=x['drop']
                totals['active_cf']+=x['cf_active']
                loss[source+'_fm'].append(x['fm'])
                if source=='cf':
                    seen_cf.add(x['context']);loss['cf'].append(x['cf'])
                    assert x['cf_active']==(not x['drop'] and x['sigma']>=.7)
                else:
                    assert not x['cf_active'] and x['cf']==0
                    seen.add((x['task'],x['demo']))
                    stages[x['phase']]+=1;tasks[x['task']]+=1
                    if x['task']==9:
                        book[x['phase']]+=1
            loss['elapsed'].append(r['elapsed'])
    assert totals['cf']==2*final and totals['expert']==4*final and len(seen)==442
    return dict(counts=dict(totals),all_phases=dict(stages),book_phases=dict(book),expert_tasks=dict(tasks),
                unique_cf_contexts=len(seen_cf),updates=final),totals_loss


def metrics(row):
    rs=row['rows']
    vals=lambda fn:float(np.mean([fn(r) for r in rs]))
    wrist=[v['response'] for r in rs for v in r['wrist_flow']]
    return dict(checkpoint=row['step'],scale=row['scale'],seed=row['seed'],following=row['following'],
        mean_response_pct=100*row['mean_response'],median_response_pct=100*row['median_response'],
        direction_cos=vals(lambda r:r['cos']),own_a=vals(lambda r:r['own'][0]),own_b=vals(lambda r:r['own'][1]),
        external_delta=vals(lambda r:r['external']['mae']),wrist_delta=vals(lambda r:r['wrist']['mae']),
        external_gt_mae=vals(lambda r:r['external']['quality_gt_mae']),wrist_gt_mae=vals(lambda r:r['wrist']['quality_gt_mae']),
        wrist_flow=float(np.mean(wrist)) if wrist else 0.,
        pure_response_pct=100*vals(lambda r:r['pure']['guided_projection']),seconds=row['median_seconds'])


def report(root):
    cfg=read(root/'cfg_selection.json')
    done=read(root/'train_done.json')
    manifest=read(root/'manifest.json')
    draws,loss=train_draws(root,done['final'])
    training_seconds=sum(max(row['elapsed']) for row in loss.values())
    wall_seconds=(root/'train_done.json').stat().st_mtime-(root/'configuration.json').stat().st_mtime
    trials=[]
    closure=[]
    detailed_rows=[]
    for step in checkpoints(root):
        for scale,seed in itertools.product((1.,1.5,2.),(173,271,409)):
            x=read(root/'val'/f'{step:04d}'/f'cfg{scale:g}'/f'seed{seed}'/'metrics.json')
            row=metrics(x)
            trials.append(row)
            for d in x['rows']:
                detailed_rows.append(dict(step=step,scale=scale,seed=seed,task=d['task'],context=d['context'],
                    follow=int(d['follow']),response_pct=100*d['response'],cos=d['cos'],
                    own_a=d['own'][0],own_b=d['own'][1],ext=d['external']['mae'],wrist=d['wrist']['mae'],
                    pure_response_pct=100*d['pure']['guided_projection'],montage=d['montage']))
        for scale,ep in itertools.product(cfg[str(step)]['runs'],(14,22,43)):
            closure.append(read(root/'closed'/f'{step:04d}'/f'cfg{scale:g}'/f'demo{ep}'/'metrics.json'))
    for path,rows in [('sweep.csv',trials),('per_pair.csv',detailed_rows)]:
        with (root/path).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    save(root/'train_sampling.json',draws)
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for k in ('cf_fm','expert_fm','cf'):
        values=np.array([np.mean(loss[x][k]) for x in sorted(loss)])
        axes[0].plot(np.arange(100,len(values)+1),np.convolve(values,np.full(100,.01),mode='valid'),label=k)
    val=[metrics(read(p)) for p in sorted(root.glob('val/*/cfg1/seed173/metrics.json'))]
    axes[1].plot([r['checkpoint'] for r in val],[r['median_response_pct'] for r in val],marker='o')
    axes[1].set_ylabel('Val median movement response (%)')
    axes[0].legend()
    for a in axes:a.grid(alpha=.2);a.set_xlabel('Optimizer updates')
    fig.savefig(root/'curves.png',dpi=150);plt.close(fig)
    gates=[]
    for step in checkpoints(root):
        for scale in cfg[str(step)]['runs']:
            ex=[x for x in closure if x['checkpoint']==step and x['scale']==scale]
            assert {x['demo'] for x in ex}=={14,22,43}
            per=next(r for r in cfg[str(step)]['per_cfg'] if r['scale']==scale)
            grasp=sum(r['grasp'] for r in ex);place=sum(r['place'] for r in ex)
            gates.append(dict(checkpoint=step,scale=scale,following=per['following'],intersection=per['intersection'],
                grasp=grasp,place=place,collisions=sum(r['collision'] for r in ex),
                passed=min(per['following'])>=5 and grasp==3 and place>=2))
    save(root/'gate.json',gates)
    lines=['# B1 全阶段混训与轨迹引导验证','',
        '本实验同时扩大同初态 CF 对、加入完整专家滑窗并训练轨迹 Dropout。锁定的反事实面板有 6 个未见初态，每配置用 3 个固定推理种子。放置测量来自三个锁定 Val 抓书初态的真实仿真。','',
        '## 设计与实际用量','',
        f"官方 Robot-Video 预训练视频主干独立初始化，冻结 Wan VAE、VTA 动作专家和下游 A。轨迹编码器及视频 Q/V LoRA 沿用旧 B1。实际训练 {done['final']:,} 次优化器更新，按各步最慢卡累计 {training_seconds/3600:.2f} 小时。从首次开训到最后在线 Val 共 {wall_seconds/3600:.2f} 小时，含一次在 500 步评测遇到的同步故障与恢复。每步 2 对 CF 和 4 个专家窗口，有效 batch 8。FM 按 8 条平均，B1 差分按 2 个 CF 对槽平均。仅未 Dropout 且 σ≥0.7 的 CF 对贡献差分。",'',
        f"筛选 {len(manifest['train'])} 个 CF 对，覆盖 {draws['unique_cf_contexts']} 个 Train 初态、全 10 任务。拒绝 {len(manifest['rejected'])} 对。专家覆盖 442 条 Train 演示。整对 CF Dropout 实测 {draws['counts']['drop_cf']/draws['counts']['cf']:.2%}，专家为 {draws['counts']['drop_expert']/draws['counts']['expert']:.2%}。",'',
        '下面的阶段以原动作夹爪符号、闭爪后时间、轨迹完成进度和抓书末端接近最终位置划分。它们是采样代理分类，真实持物与释放由仿真接触验证。','']
    def table(header,rows):
        lines.extend(['| '+' | '.join(header)+' |','| '+' | '.join('---' for _ in header)+' |'])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows);lines.append('')
    table(['专家阶段','全任务窗口（占比）','抓书窗口（占比）'],
        [[phase,*[f"{group.get(phase,0):,} ({group.get(phase,0)/sum(group.values()):.1%})"
                  for group in (draws['all_phases'],draws['book_phases'])]]
         for phase in ('open','lift_transition','carry','near_slot','tail')])
    lines+=['## 锁定 Val 反事实扫参','',
        '按 CFG=1、种子 173 的跟随数及位移中位数选 checkpoint。每个所选 checkpoint 单独扫 CFG，先比较三个种子中最差的跟随数，依次比较三种子成功交集、总跟随数和响应中位数。下表其余指标均在六对上聚合，位移分母为真实两支平移动作差的长度。纯噪声响应对同一状态下的两分支反事实 flow 差给出有符号投影。','']
    table(['更新步','CFG','种子','跟随 /6','位移均值 / 中位数 %','方向余弦','自身 GT 余弦 A / B','外图 / 腕图差 /255','腕光流','纯噪声 %','秒 / 块'],
        [[r['checkpoint'],r['scale'],r['seed'],r['following'],
          f"{r['mean_response_pct']:.1f} / {r['median_response_pct']:.1f}",f"{r['direction_cos']:.3f}",
          f"{r['own_a']:.2f} / {r['own_b']:.2f}",f"{r['external_delta']:.2f} / {r['wrist_delta']:.2f}",
          f"{r['wrist_flow']:+.3f}",f"{r['pure_response_pct']:+.2f}",f"{r['seconds']:.2f}"] for r in trials])
    lines+=['## 真仿真闭环','',
        '沿用 16 步重观测与 500 Hz 双指接触。从 t=0 执行，截止为专家时限 +160。历史基线在第 800 步结束。下表同步裁切其已记录的真实轨迹到新协议时限，进行等时长逐例比较。','']
    prior=[]
    history=SOURCE.parent/'b1-placement-MEDRchx6'
    for ep in (14,22,43):
        base=read(SOURCE/'multi/B1/closed/empty'/f'sim_{ep}_empty.json')
        deadline=base['paired_horizon']+160
        active=read(history/f'demo{ep}'/'original.json')['rows'][:deadline]
        peak=max(r['peak_n'] for r in active)
        xy=100*min(float(np.linalg.norm(r['book_delta'][:2])) for r in active)
        lift=100*max(r['lift_m'] for r in active)
        prior.append(['旧 B1 同时限',1.,ep,bool(stable_lift(active,.02)),any(r['success'] for r in active),peak>=5,
                      f'{peak:.1f}',deadline,f'{lift:.2f}',f'{xy:.2f}','—'])
    table(['更新步','CFG','Val','双指抓起','放入后格','碰撞','峰值力 N','步','抬高 cm','最小书 XY cm','拼图'],
        prior+
        [[r['checkpoint'],r['scale'],r['demo'],r['grasp'],r['place'],r['collision'],f"{r['peak_force_n']:.1f}",r['steps'],
          f"{r['peak_height_cm']:.2f}",f"{r['book_min_xy_cm']:.2f}",
          ' · '.join(f"[{i+1}]({Path(p).relative_to(root)})" for i,p in enumerate(r['montages']))] for r in closure])
    table(['更新步','CFG','三种子成功','共同成功对数','抓起','放置','碰撞','过门槛'],
         [[r['checkpoint'],r['scale'],r['following'],r['intersection'],r['grasp'],r['place'],r['collisions'],r['passed']] for r in gates])
    lines+=['三种子门槛按每个种子均达到 5/6 判断，同时报告共同成功的初态数。没有执行隔离 Test。','',
        '[训练与监控曲线](curves.png) · [逐对指标及双视角拼图路径](per_pair.csv) · [完整数据 manifest](manifest.json) · [启动自检](smoke.json) · [零初始化 CFG 自检](cfg_selfcheck.json)']
    lines+=['','## 给定时钟下的失败定位','']
    timing_rows=[]
    for r in closure:
        if r['place']:
            continue
        ep=r['demo'];step=r['checkpoint'];scale=r['scale']
        controls=read(root/'closed'/f'{step:04d}'/f'cfg{scale:g}'/f'demo{ep}'/'trajectory.json')['controls']
        end=read(SOURCE/'multi/B1/closed/empty'/f'sim_{ep}_empty.json')['paired_horizon']
        row=controls[min(end,len(controls))-1]
        held_before=any(x['book_in_xy'] and x['lift_m']>=.02 and bool(x['fingertips']) for x in controls[:end])
        collisions_before=sum(x['impact_tick'] is not None for x in controls[:end])
        timing_rows.append([step,scale,ep,end,f"{100*np.linalg.norm(row['book_delta'][:2]):.1f}",
            f"{100*row['book_delta'][2]:+.1f}",held_before,collisions_before])
    if timing_rows:
        table(['更新步','CFG','Val','专家终点控制步','该时刻书 XY cm','书相对后格 Z cm','此前持书进入后格 XY','此前碰撞控制数'],timing_rows)
    lines+=['阶段混入、CF 扩展和 Dropout 一起变化，当前证据无法分离 50/50 配比和编码器容量的独立效应。专家时钟表定位已观察到的偏差是否在条件耗尽前发生。CFG 的碰撞对照只覆盖 1.0 和实际闭环验证的 Val 最佳尺度。','']
    keep={0,2000,done['best'],done['final']}
    removable=[p for p in root.glob('checkpoint_*.pt') if int(p.stem.split('_')[-1]) not in keep]
    assert all((root/f'checkpoint_{step:04d}.pt').is_file() for step in keep)
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    # Once every requested evaluation is present, remove only intermediates of this run.
    cleanup=[dict(path=str(p),bytes=p.stat().st_size) for p in removable]
    for p in removable:
        p.unlink()
    save(root/'cleanup.json',dict(kept_steps=sorted(keep),deleted=cleanup,bytes_released=sum(r['bytes'] for r in cleanup)))
    print(json.dumps(gates),flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
