"""Aggregate all ranks and sealed V2 evaluations, requiring complete evidence."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def training_summary(out,cfg):
    root = out/'training'
    slots = Counter()
    curves = defaultdict(list)
    keys = ['weighted', 'action', 'grad_video', 'grad_action', 'peak_gib', 'seconds']
    ranks = [(root/f'rank_{r}.jsonl').open() for r in range(8)]
    try:
        for step, lines in enumerate(zip(*ranks, strict=True), 1):
            rows = [json.loads(line) for line in lines]
            assert all(r['step'] == step and len(r['meta']) == 8 for r in rows)
            for r in rows:
                for m in r['meta']:
                    slots[m['source']] += 1
            for key in keys:
                reducer = np.max if key in ('seconds','peak_gib') else np.mean
                curves[key].append(float(reducer([r[key] for r in rows])))
            for idx, name in enumerate(('injector_lr','video_lora_lr','action_lr')):
                curves[name].append(rows[0]['lr'][idx])
            for region in ('native','motion','interaction','wrist'):
                num, den = np.sum([r['region'][region] for r in rows], axis=0)
                curves[region].append(float(num/den) if den else None)
        batches=cfg['steps']*cfg['world']
        assert len(curves['action'])==cfg['steps']
        assert slots=={'cf':batches*cfg['cf_per_rank'],'expert':batches*cfg['expert_per_rank']}
    finally:
        for rank in ranks:
            rank.close()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, series in zip(axes.flat, [('weighted','action','native'),('motion','interaction','wrist'),
                                       ('grad_video','grad_action'),('injector_lr','video_lora_lr','action_lr')]):
        for key in series:
            x=np.asarray(curves[key],dtype=float).reshape(-1,50)
            ax.plot(np.arange(1,len(x)+1)*50,np.nanmean(x,axis=1),label=key)
        ax.set_xlabel('optimizer update (50-step means)')
        ax.legend()
    fig.savefig(out/'training_curves.png',dpi=160)
    plt.close(fig)
    return dict(shared_windows=dict(slots),step_count=len(curves['action']),peak_gib=max(curves['peak_gib']),
                median_slowest_rank_seconds=float(np.median(curves['seconds'])),curves=curves)


def evaluation(out, step, modes):
    root = out/f'eval_{step:04d}'
    result = {}
    local_entries = read(out/'local44.json')
    if 'local' in modes:
        groups = defaultdict(list)
        swaps = []
        for i,entry in enumerate(local_entries):
            d=root/'local'/f'{i:02d}'
            measured=read(d/'metrics.json')
            assert measured['stage']==entry['stage']
            swaps.append(read(d/'interventions.json'))
            for group, metrics in measured['scores'].items():
                groups[group].append(metrics['16'])
        result['local']={group:{field:float(np.mean([r[field] for r in rows]))
                               for field in ('endpoint_cm','path_px','endpoint_degrees','translation_mae','rotation_mae',
                                             'grip_accuracy','target_contact','bilateral','stable_lift','released','collision')}
                         for group,rows in groups.items()}
        signed=[v for s in swaps if 'paired_MOVE' in s for v in s['paired_MOVE']['signed_response_pixels']]
        result['paired_interventions']=dict(move_valid_controls=len(signed),
            move_positive_fraction=float(np.mean(np.array(signed)>0)) if signed else None,
            terminal_close_width_narrower=sum(s['paired_GRIP']['endpoint_width_close_minus_open_mm']<0 for s in swaps),
            grip_pairs=len(swaps))
    if 'tier1' in modes:
        tiers=defaultdict(list)
        for i,entry in enumerate(read(out/'tier1.json')['operations']):
            m=read(root/'tier1'/str(i)/'metrics.json')
            assert m['kind']==entry['kind']
            tiers[m['kind']].append(m)
        result['tier1']={k:dict(n=len(v),first_hit=sum(x['first_hit'] is not None for x in v),
            final=sum(x['final'] for x in v),early_close=sum(bool(x['first_close'] and x['first_close']['distance_cm']>6) for x in v),
            any_close=sum(x['first_close'] is not None for x in v)) for k,v in tiers.items()}
    if 'long' in modes:
        groups=defaultdict(list)
        for pair in read(out/'Val-v2-spatial.json')['pairs']:
            parent=root/'long'/pair['kind']/f"{pair['task']}_{pair['demo']}"
            groups[pair['kind']].append([read(parent/str(i)/'metrics.json') for i in (0,1)])
        result['tier2a']={k:dict(pairs=len(v),both=sum(all(m['success'] for m in p) for p in v),
            single=sum(m['success'] for p in v for m in p),first_object=sum(m['first_object_completed'] for p in v for m in p),
            collision=sum(any(r['peak_n']>=5 for r in m['rows']) for p in v for m in p)) for k,v in groups.items()}
    return result


def main(out):
    cfg=read(out/'candidate_config.json')
    total=cfg['steps']
    tr=training_summary(out,cfg)
    ev={int(s):evaluation(out,int(s),modes) for s,modes in cfg['evaluation'].items()}
    (out/'training_statistics.json').write_text(json.dumps(tr))
    (out/'evaluation_statistics.json').write_text(json.dumps(ev,indent=2))
    final=ev[total]
    lines=['# V2 正式训练与评测','',f'{total:,} 次优化。实测共享窗口 {tr["shared_windows"]}。峰值 {tr["peak_gib"]:.2f} GiB。',
           '',f'[训练曲线]({out/"training_curves.png"}) · [工程审计]({out/"engineering_report.md"})',
           '','## 44 窗同状态执行','', '| 组 | 16 步终点误差 cm | 路径误差 px | 夹爪符号准确率 |','|---|---:|---:|---:|']
    for k,r in final['local'].items():
        lines.append(f"| {k} | {r['endpoint_cm']:.2f} | {r['path_px']:.2f} | {r['grip_accuracy']:.1%} |")
    lines+=['','## 固定意图单段','', '| 操作 | 首达 | 终态达成 |','|---|---:|---:|']
    for k,r in final['tier1'].items():
        lines.append(f"| {k} | {r['first_hit']}/{r['n']} | {r['final']}/{r['n']} |")
    lines+=['','## 长程 Tier 2a','', '| 基准 | 双通 | 单路成功 | 第一物体完成 |','|---|---:|---:|---:|']
    for k,r in final['tier2a'].items():
        lines.append(f"| {k} | {r['both']}/{r['pairs']} | {r['single']}/{2*r['pairs']} | {r['first_object']}/{2*r['pairs']} |")
    lines+=['','Tier 2a 使用仿真 Mask 和 Oracle 切段。纯视觉 Tier 2b 须有独立测量。',
            '', f'[各节点统计及干预数据]({out/"evaluation_statistics.json"}) · [最终节点逐例记录与视频]({out/f"eval_{total:04d}"})']
    (out/'formal_report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
