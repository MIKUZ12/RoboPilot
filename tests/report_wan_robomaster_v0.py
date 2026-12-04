"""Generate the V0 report only from completed training and closed-loop artifacts."""

from collections import Counter
from pathlib import Path

from wan_robomaster_v0_data import read


def value(x,digits=2):
    return '—' if x is None else f'{x:.{digits}f}'


def output(out):
    train=read(out/'train_summary.json')
    closed=read(out/'val_closed_summary.json')
    protocol=read(out/'protocol.json')
    assert train['updates']==closed['checkpoint']==2000 and len(closed['pairs'])==12
    seeds=protocol['seed']
    segments='，'.join(f"{s['start']}–{s['end']} 步使用 {s['workers']} 卡、全局 batch {s['global_batch']}"
                      for s in train['topology_segments'])
    agg=closed['aggregate']
    examples=Counter();stages=Counter();times=Counter();movement=Counter()
    for (source,task,third,phase,motion),n in train['coverage']:
        examples[source]+=n
        stages[phase]+=n
        times[(source,third)]+=n
        movement[(source,motion)]+=n
    lines=['# Wan-RoboMaster V0 的 FM-only 闭环验收','',
           '## 摘要','',
           (f"双顺序任务双通 {agg['order']['both_success']}/6，真实顺序翻转 {agg['order']['order_flips']}/6，"
            f"双通且执行顺序均正确 {agg['order']['correct_both_order_and_success']}/6。"
            f"双路径任务双通 {agg['path']['both_success']}/6。两项共执行 24 条真实 Val 闭环。"), '',
           '## 训练与验证设置','',
           (f"从原始 Robot-Video Pretrained Wan 初始化。{segments}，每卡 6 条 CF 和 2 条专家窗口。"
            f"训练目标为原生未来视频 FM，训练 2,000 次 optimizer update。采样种子 {seeds['sampling']}，"
            f"Val 种子 {seeds['val']}，CFG 1.0，正式评测使用第 2,000 步 checkpoint。 [完整配置](protocol.json)"),'',
           (f"实际曝光 {examples['cf']:,} 次 CF 窗口、{examples['expert']:,} 次专家窗口，覆盖 "
            f"{train['distinct_seen']['cf']:,} 条 CF 与 {train['distinct_seen']['expert']:,} 条专家演示。"
            f"CF 中后段占 {(times[('cf',1)]+times[('cf',2)])/examples['cf']:.1%}，"
            f"CF 动态窗口占 {movement[('cf','dynamic')]/examples['cf']:.1%}。"
            f"窗口阶段计数为 {'、'.join(f'{k} {n:,}' for k,n in sorted(stages.items()))}。 [完整曝光统计](train_summary.json)"),'',
           (f"前后 50 步 FM 均值为 {train['first_last_50_fm'][0]:.4f} 和 {train['first_last_50_fm'][1]:.4f}。"
            f"记录的峰值显存为 {train['max_peak_GiB']:.2f} GiB。 [训练曲线](fm_curve.png) · [逐步 CSV](fm_curve.csv)"),'',
           '## 两种顺序','',
           '| Task / Val demo | 两路成功 | 顺序翻转 | 两路物体首次位移步 |',
           '| --- | --- | --- | --- |']
    for p in closed['pairs']:
        if p['kind']!='order':continue
        success=' / '.join('成功' if r['success'] else '失败' for r in p['routes'])
        timestring=' / '.join(' → '.join(f'{n} {t}' for n,t in r['order_onsets'].items()) or '—' for r in p['routes'])
        lines.append(f"| {p['task']} / {p['demo']} | {success} | {'是' if p['order_flipped'] else '否'} | {timestring} |")
    lines.extend(('', '## 两条搬运路径','',
                 '| Task / Val demo | 两路成功 | 实际 3D 分离最大 / 平均（cm） | 实际 2D 分离最大（px） | 目标路径 2D 误差（px） |',
                 '| --- | --- | --- | --- | --- |'))
    for p in closed['pairs']:
        if p['kind']!='path':continue
        success=' / '.join('成功' if r['success'] else '失败' for r in p['routes'])
        dx=' / '.join(value(r['carry_alignment']['mean_2d_px']) if r['carry_alignment'] else '—' for r in p['routes'])
        lines.append(f"| {p['task']} / {p['demo']} | {success} | {value(p['max_separation_3d_cm'])} / {value(p['mean_separation_3d_cm'])} | {value(p['max_separation_2d_px'])} | {dx} |")
    lines.extend(('', '## 失败分布与可视证据',''))
    codes={0:'完成',1:'未接近',2:'未完成抓取或交互',3:'抓取后搬运偏移或碰撞',4:'到达区域但任务谓词未满足'}
    for p in closed['pairs']:
        d=p['transport_diagnostic']
        stages=' / '.join(codes[r['stage']] if isinstance(r['stage'],int) else '完成' for r in p['routes'])
        uri=[Path(r['generated_video']).relative_to(out) for r in p['routes']]
        vis=[Path(r['execution_video']).relative_to(out) for r in p['routes']]
        overlay=[Path(r['overlay']).relative_to(out) for r in p['routes']]
        lines.append(f"- `{p['kind']} {p['task']}/{p['demo']}` 两路阶段为 {stages}。"
            f"外图跟随、解码命令和实测执行的方向余弦中位数分别为 {value(d['external_median_cos'])}、"
            f"{value(d['commanded_median_cos'])}、{value(d['executed_median_cos'])}，腕图与实测光流分叉投影为 {value(d['wrist_projection'])}。"
            f" [生成 1]({uri[0]}) · [生成 2]({uri[1]}) · [实测 1]({vis[0]}) · [实测 2]({vis[1]})"
            f" · [轨迹 1]({overlay[0]}) · [轨迹 2]({overlay[1]})")
    lines.extend(('', '腕图投影使用真实执行视频作诊断参照，2D 跟随、3D 运动分离和任务成功分别计算。'
                  '缺少跟踪值的窗口保留缺失标记。此报告只覆盖冻结 Val，未执行 Test。', '',
                  '[冻结条件清单](Val-v0-frozen/manifest.json) · [完整闭环结论](val_closed_summary.json) · '
                  '[500 步](checkpoint_0500.pt) · [1,000 步](checkpoint_1000.pt) · '
                  '[1,500 步](checkpoint_1500.pt) · [2,000 步](checkpoint_2000.pt)', ''))
    target=out/'report.md'
    temporary=target.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(target)
