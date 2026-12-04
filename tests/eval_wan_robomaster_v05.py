"""Route the original V0 evaluator to an independent post-training run."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import eval_wan_robomaster_v0_closed as original
from idm_book_data import write_json
import report_wan_robomaster_v0 as legacy_report
from wan_robomaster_v0_data import read, sha


def match(base, out, shard=None):
    prior = read(base/'val_closed_summary.json')
    assert sha(Path(original.__file__)) == prior['eval_implementation_sha256']
    assert sha(out / 'Val-v0-frozen/manifest.json') == prior['immutable_conditions_sha256']
    assert sha(out / 'Val-v0-frozen/seal.json') == sha(base / 'Val-v0-frozen/seal.json')
    sealed = original.lockfile(base)

    def load_original_conditions(path):
        assert path == out
        return sealed

    with patch.object(original, 'lockfile', load_original_conditions):
        if shard is not None:
            original.run(out, shard, 2)
            return
        with patch.object(legacy_report, 'output', lambda _: None):
            original.summary(out)
    now = read(out/'val_closed_summary.json')
    assert now['immutable_conditions_sha256'] == prior['immutable_conditions_sha256']
    assert now['eval_implementation_sha256'] == prior['eval_implementation_sha256']
    report(base, out, prior, now)


def value(x):
    return '—' if x is None else f'{x:.2f}'


def report(base, out, prior, now):
    training, config = read(out/'train_summary.json'), read(out/'protocol.json')
    stages = lambda overview: Counter(str(r['stage']) for p in overview['pairs'] for r in p['routes'])
    comparisons = []
    for a,b in zip(prior['pairs'],now['pairs'],strict=True):
        name = a['kind'], a['task'], a['demo']
        assert name == (b['kind'], b['task'], b['demo'])
        for left,right in zip(a['routes'],b['routes'],strict=True):
            assert all(left[k] == right[k] for k in
                       ('same_initial_fingerprint','seed','condition_sha256','horizon','route'))
        comparisons.append(dict(case=list(name), v0=a, v05=b))
    write_json('paired_v0_v05.json',dict(comparisons=comparisons,
        parent=prior['aggregate'], post=now['aggregate'], parent_stages=stages(prior),
        post_stages=stages(now)),out)

    def native_success(x):
        return sum(g['task_success'] for g in x['aggregate'].values())

    lines = ['# Wan-RoboMaster V0.5 续训与锁定 Val 验收', '',
             '## 摘要', '',
             f"冻结清单 24 条真实闭环，原 V0 成功 {native_success(prior)}/24，V0.5 成功 {native_success(now)}/24。"
             '本轮同时改变数据配比、事件采样及 FM 空间权重，结果仅支持对该组合配方作比较。', '',
             '## 数据与训练', '',
             f"以 V0-2000 模型参数初始化，重新创建 AdamW。{config['gpus']} 张 H20，每卡 5 CF + 3 专家，"
             f"全局 batch {config['effective_global_batch']}，独立训练 {training['updates']} 步。"
             'Injector / LoRA 起点学习率为 3e-5 / 1e-5，Cosine 衰减至 10%。',
             '最终 checkpoint 用于原版闭环评测，种子 173、CFG 1.0、空文本，冻结 A。', '',
             '| 来源 | 互斥类别 | 曝光数 | 本来源占比 | 独立轨迹 |', '|---|---|---:|---:|---:|']
    totals = Counter()
    for (source,_), count,_ in training['stage_exposure']:
        totals[source] += count
    for (source,label),count,unique in training['stage_exposure']:
        lines.append(f'| {source} | {label} | {count:,} | {count/totals[source]:.1%} | {unique:,} |')
    lines.extend(('',f"关键事件合计 {training['event_fraction']:.1%}。外图运动权重由同状态臂与目标实例分割的"
                  '逐帧变化区域构成，7 px 邻域扩张后映射到 8×8 latent 网格。腕图全未来区域原始权重 1.5。'
                  '取 4 个未来 latent 步、排除当前帧及无效位置后，将逐样本权重均值归一化为 1。'
                  '未来分割仅参与损失计算。', '',
                  f"权重 FM 首尾 50 步均值 {training['first_last_50_fm'][0]:.4f} → {training['first_last_50_fm'][1]:.4f}。"
                  f"中位单步 {training['step_median_s']:.2f} s，峰值显存 {training['max_peak_GiB']:.2f} GiB。"
                  ' [训练曲线](fm_curve.png) · [训练配置](protocol.json)', '',
                  '## 双顺序、双路径及失败分布','',
                  '| 指标 | V0-2000 | V0.5 +2,000 |','|---|---:|---:|'))
    metrics = [('双顺序双通','order','both_success'),('完整顺序翻转','order','order_flips'),
               ('双路径双通','path','both_success')]
    for label,kind,key in metrics:
        lines.append(f"| {label} | {prior['aggregate'][kind][key]}/6 | {now['aggregate'][kind][key]}/6 |")
    for kind in ('order','path'):
        lines.append(f"| {kind} 单路成功 | {prior['aggregate'][kind]['task_success']}/12 | {now['aggregate'][kind]['task_success']}/12 |")
    for key,label in [('1','未接近'),('2','未抓起或未交互'),('3','搬运偏移或碰撞'),('4','未满足最终谓词')]:
        lines.append(f'| {label} | {stages(prior)[key]} | {stages(now)[key]} |')
    lines.extend(('', '各指标按 V0 → V0.5 显示。方向余弦分别对应生成外图、Frozen A 指令与真实执行。'
                     '腕图数值为生成分叉相对实际腕图光流的投影。', '',
                 '| 配对 | 任务成功 | 顺序翻转 | 3D 最大／平均分离 cm | 2D 最大分离 px | 两路目标 2D 误差 px | 方向余弦 外／指令／执行 | 腕图投影 |',
                  '|---|---|---|---|---|---|---|---|'))
    for pair in comparisons:
        kind,task,demo = pair['case']
        a,b = pair['v0'],pair['v05']
        stage = lambda p: '/'.join('成' if r['success'] else str(r['stage']) for r in p['routes'])
        predicate = lambda p: ('是' if p['order_flipped'] else '否') if kind=='order' else '—'
        sep = lambda p: f"{value(p['max_separation_3d_cm'])}/{value(p['mean_separation_3d_cm'])}"
        error = lambda p: '/'.join(value(r['carry_alignment']['mean_2d_px'] if r['carry_alignment'] else
                                         r['mean_timed_2d_error_px']) for r in p['routes'])
        cos = lambda p: '/'.join(value(p['transport_diagnostic'][k]) for k in
                  ('external_median_cos','commanded_median_cos','executed_median_cos'))
        wrist = lambda p: value(p['transport_diagnostic']['wrist_projection'])
        lines.append(f"| {kind} {task}/{demo} | {stage(a)} → {stage(b)} | {predicate(a)} → {predicate(b)} | "
                     f"{sep(a)} → {sep(b)} | {value(a['max_separation_2d_px'])} → {value(b['max_separation_2d_px'])} | "
                     f"{error(a)} → {error(b)} | {cos(a)} → {cos(b)} | {wrist(a)} → {wrist(b)} |")
    lines.extend(('', '表内 1–4 是失败阶段。路径误差限搬运区段，双顺序使用整条轨迹误差。', '', '## 生成与执行证据',''))
    for pair in comparisons:
        kind,task,demo=pair['case']
        b=pair['v05']
        views=[]
        for route in b['routes']:
            files=[Path(route[k]).relative_to(out) for k in ('generated_video','execution_video','overlay')]
            views.append(' · '.join(f'[{tag} {route["route"]}]({file})'
                                    for tag,file in zip(('生成','实测','轨迹'),files,strict=True)))
        lines.append(f"- {kind} {task}/{demo}。原评估器的诊断为 `{b['transport_diagnostic']['observation']}`。"
                     f" {' ／ '.join(views)}")
    lines.extend(('', '## 验证边界','',
                  '同初态、条件文件哈希、评测代码与种子已经逐例核对。'
                  '单配置、单种子的对照能定位流程中发生分歧的环节，无法分离每项续训改动的贡献。未访问 Test。', '',
                  '[V0-2000 只读故障归因](v0_2000_forensics.md) · [逐例配对数据](paired_v0_v05.json) · '
                  '[V0.5 +2,000 步](checkpoint_2000.pt)', ''))
    (out/'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=('run','summary'))
    p.add_argument('--shard',type=int,default=0)
    a=p.parse_args()
    match(a.base.resolve(),a.out.resolve(),a.shard if a.mode=='run' else None)
