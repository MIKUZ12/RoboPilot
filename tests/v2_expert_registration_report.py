"""Aggregate the archived-frame and controlled-replay registration evidence."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from v2_expert_registration_stats import BASE, LIMITS, inputs, quantiles


def fmt(value, precision=3):
    return f'{value:,.{precision}f}' if isinstance(value,float) else f'{value:,}'


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(map(str,row)) + ' |' for row in rows]]


def passed(values):
    return values is not None and all(value<=threshold for value,threshold in zip(values,LIMITS[3:],strict=True))


def label_unchanged(r):
    return (r.get('substep_mask_pixel_changes')==0 and not r['substep_touch_changed']
            and not r['substep_held_changed'])


def strict_same_geometry(r):
    # The 1e-8 metre tolerance is the Canonical geometry identity check, in mm here.
    return (label_unchanged(r) and r['substep_arm_center_change_mm']<=1e-5
            and r['substep_objects_change_mm']<=1e-5 and r['rotation_error_deg']<=1e-6)


def counts(data):
    b=np.asarray([r['baseline'] for r in data])
    vis=np.asarray([r['site_corrected'] for r in data])
    sub=[r for r in data if r['previous_substep'] is not None]
    z=np.asarray([r['previous_substep'] for r in sub])
    return dict(n=len(data),reproduced=sum(r['archived_reproduced'] for r in data),
                site_toggled=sum(bool(r['visual_sites']) for r in data),
                site_only_gate=sum(r['site_certified'] for r in data),
                site_only_gate_label_same=sum(r['site_certified'] and label_unchanged(r) for r in sub),
                site_strict=sum(r['site_certified'] and strict_same_geometry(r) for r in sub),
                site_exact=sum(r['site_certified_byte_exact'] for r in data),
                substep_gate=sum(passed(r['previous_substep']) for r in sub),
                substep_exact=sum(r['substep_byte_exact'] for r in sub),
                substep_mask_changes=sum(r['substep_mask_pixel_changes']>0 for r in sub),
                substep_touch_changes=sum(r['substep_touch_changed'] for r in sub),
                substep_held_changes=sum(r['substep_held_changed'] for r in sub),
                substep_close_position=sum(r['substep_raw_eef_error_mm']<.01 for r in sub),
                raw_eef_error=quantiles(np.asarray([r['eef_error_mm'] for r in data])),
                substep_eef_error=quantiles(np.asarray([r['substep_raw_eef_error_mm'] for r in sub])),
                arm_mm=quantiles(np.asarray([r['substep_arm_center_change_mm'] for r in sub])),
                obj_mm=quantiles(np.asarray([r['substep_objects_change_mm'] for r in sub])),
                external=(quantiles(b[:,0]),quantiles(vis[:,0]),quantiles(z[:,0])),
                wrist=(quantiles(b[:,1]),quantiles(vis[:,1]),quantiles(z[:,1])))


def distribution_plot(out,replay):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    methods=(('baseline','Archived render','#2563eb'),('site_corrected','Restore display sites','#c45d00'),
             ('previous_substep','Restore sites + rewind 2 ms','#137950'))
    for view,ax in enumerate(axes):
        for key,desc,color in methods:
            x=np.sort([r[key][view] for r in replay if r[key] is not None])
            ax.plot(x,np.arange(1,len(x)+1)/len(x),label=desc,color=color,lw=2)
        ax.set_xscale('symlog',linthresh=.001)
        ax.axvline(1,color='#595959',ls='--',lw=1,label='Archived MAE gate')
        ax.set(xlabel='RGB MAE (8-bit intensity)',ylabel='Fraction of trigger frames',
               title=('External view','Wrist view')[view],ylim=(0,1.04))
        ax.grid(alpha=.25)
    axes[1].legend(loc='lower right',fontsize=8)
    fig.savefig(out/'rgb_error_cdf.png',dpi=150)
    plt.close(fig)


def main(out):
    dossier=json.loads((out/'archived_statistics.json').read_text())
    replay_dir=out/'substep'
    with (replay_dir/'frame_replay.jsonl').open() as handle:
        replay=list(map(json.loads,handle))
    by_frame={(r['row'],r['frame']):r for r in replay}
    assert len(by_frame)==len(replay)==dossier['distributions']['trigger_frames']['n']==9751
    with (out/'rejected_frame_union.csv').open() as f:
        assert {(int(r['row']),int(r['frame'])) for r in csv.DictReader(f)}==set(by_frame)
    by_task=defaultdict(list)
    for r in replay:
        by_task[r['task']].append(r)
    total=counts(replay)
    task={k:counts(v) for k,v in by_task.items()}
    cases=[r for r in replay if r.get('figure')]
    temporal=Counter(r['best_wrist_state_offset'] for r in cases)
    names=Counter(site for r in replay for site in r['visual_sites'])
    joint_cases=sum(r['max_joint_delta_rad']<=1e-8 for r in cases)
    _,groups=inputs()
    old_view={}
    with (BASE/'episode_audit.jsonl').open() as f:
        for episode in map(json.loads,f):
            if episode['source']=='expert':
                for op in episode['old_spans']:
                    old_view[episode['row'],op['start']]=op['finite'] and op['out_of_image']==0
    distribution_plot(out,replay)
    windows=defaultdict(Counter)
    columns=['task','episode','row','t','old_start','object','operation','trigger_frames',
             'same_state_site_pass_existing_gates','unchanged_discrete_labels_after_substep','strict_same_geometry',
             'same_state_site_bit_exact','site_pass_with_old_visibility','strict_pass_with_old_visibility',
             'substep_rgb_gate_only','rewind_if_any_changed_mask','rewind_if_any_changed_contact']
    with (out/'window_recovery_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,columns)
        w.writeheader()
        for idx,entries in groups.items():
            for entry in entries:
                source=[by_frame[idx,t] for t in json.loads(entry['violating_frames'])]
                site=all(r['site_certified'] for r in source)
                strict=site and all(strict_same_geometry(r) for r in source)
                view=old_view[idx,int(entry['old_start'])]
                flags=dict(same_state_site_pass_existing_gates=int(site),
                           unchanged_discrete_labels_after_substep=int(site and all(label_unchanged(r) for r in source)),
                           strict_same_geometry=int(strict),
                           same_state_site_bit_exact=int(all(r['site_certified_byte_exact'] for r in source)),
                           site_pass_with_old_visibility=int(site and view),
                           strict_pass_with_old_visibility=int(strict and view),
                           substep_rgb_gate_only=int(all(passed(r['previous_substep']) for r in source)),
                           rewind_if_any_changed_mask=int(any(r.get('substep_mask_pixel_changes',0)>0 for r in source)),
                           rewind_if_any_changed_contact=int(any(r.get('substep_touch_changed') or r.get('substep_held_changed')
                                                                 for r in source)))
                w.writerow({k:entry[k] for k in columns[:7]}|{'trigger_frames':entry['violating_frames']}|flags)
                common=entry['task']
                keys=['all',common]
                if (common,entry['object'],entry['operation'])==('0','moka_pot_1','Pick'):
                    keys.append('moka_pick')
                for key in keys:
                    windows[key]['denominator']+=1
                    windows[key].update(flags)
    s=dict(frame_summary=total,by_task=task,windows=windows,
           diagnostic_cases=len(cases),best_state_offset_in_20hz_steps=temporal,
           number_cases_identical_joints=joint_cases,visual_sites=names)
    (out/'root_cause_summary.json').write_text(json.dumps(s,indent=2)+'\n')
    with (out/'paired_witnesses.jsonl').open('w') as f:
        for r in cases:
            print(json.dumps(r),file=f)
    lines=['# V2 Expert 的 18,423 个 Canonical 拒收窗根因审计','',
           '只访问 Canonical Train。历史门槛、训练数据池和权重保持原样。原 HDF5 中存双视角 RGB，Expert Canonical '
           'HDF5 存状态派生的点、接触、分割和配准误差。图中的 “Canonical RGB” 按历史方法从同一 XML 与状态重渲染。','',
           '## 历史规则','',
           '比较 HDF5 原帧 RGB[t]（沿图像高翻转一次）和同一 episode 的 states[t+1] 经 sim.forward 后渲染的 RGB。'
           '两个视角分别为 agentview 和 robot0_eye_in_hand，归档及重渲染均为 128×128 uint8。取同一 raw 索引 RGB[t] 的 proprio[t] '
           '与恢复状态的 proprio 比较。','',
           *table(['量','公式','门槛'],[
               ['EEF 三维误差','1000 × 两个 EEF 三维位置差的欧氏范数','≤1 mm'],
               ['EEF 外图误差','用同一固定 agentview 相机投影两个 EEF 位置，再取像素欧氏距离','≤0.35 px'],
               ['手指误差','1000 × 左右指关节差的最大绝对值','≤1 mm'],
               ['逐视角 RGB MAE','对 128×128×3 个像素通道的 8-bit 绝对差取平均','≤1'],
               ['逐视角大差像素比例','任一通道绝对差严格大于 12 的像素数 / 16384','≤2%']]),'',
           '7 个量均达标才将该帧标为 frame_ok。起点 t 需要 obs[t:t+17] 的 17 帧全部通过，监督动作是 Canonical '
           'actions[t:t+16]，来源为原始 HDF5 actions[t+1:t+17]。本轮按 episode 验证了实际动作数组相等。'
           '旧窗口由 17 帧合取判定，因此独立异常帧和拒收窗必须分开计数。旧状态门槛未直接检查末端旋转。'
           f' [原配准实现]({Path(__file__).resolve().parent}/build_wan_robomaster_canonical.py:275)','',
           '## 归档数值与覆盖','',
           f'这 18,423 个窗归并到 {total["n"]:,} 个独立拒收触发帧、{dossier["unique_episodes"]["all"]} 个 Expert episode。'
           f'按帧互斥，外图独有 {dossier["trigger_counts"]["all"]["external_only"]:,}，'
           f'腕图独有 {dossier["trigger_counts"]["all"]["wrist_only"]:,}，双视角共同失败 '
           f'{dossier["trigger_counts"]["all"]["both_views"]:,}。外图异常出现在 {dossier["unique_episodes"]["external"]} 条演示，'
           f'腕图异常出现在 {dossier["unique_episodes"]["wrist"]} 条。只有 1 个独立帧同时触发状态量门槛，落入 17 个重叠窗。','',
           *table(['总体','帧数','外图 MAE P50/P95/最大','腕图 MAE P50/P95/最大',
                   '外图大差比例 P50/P95/最大','腕图大差比例 P50/P95/最大'],[
                       [p,d['n'], *[' / '.join(fmt(d['metrics'][key]['all'][q]*scale) for q in ('p50','p95','max'))
                                    for key,scale in (('external_mae',1),('wrist_mae',1),('external_changed',100),('wrist_changed',100))]]
                       for p,d in dossier['distributions'].items()]),'',
           '上表比例按百分数表示。下表只统计触发对应指标的独立异常帧。超过量为实测减去原门槛，比例超过量以百分点计。','',
           *table(['指标','超阈值帧','超过量 P50','P95','最大'],[
               [k,v['n_exceed'],*[fmt(v['excess_over_limit'][q]*(100 if 'changed' in k else 1))
                                    for q in ('p50','p95','max')]]
               for k,v in dossier['distributions']['trigger_frames']['metrics'].items()
               if k.startswith(('external','wrist'))]),'',
           '## 同状态干预与成因','',
           f'逐帧重现历史注册数值 {total["reproduced"]:,}/{len(replay):,}。'
           '方案 A 保持历史渲染。方案 B 在同一 qpos/qvel 下只恢复 LIBERO 可视 site 的 RGBA。'
           '方案 C 保持 B 的可视设置，按归档速度将 Euler qpos 回推一个物理子步，并重新计算位姿。'
           'C 是时序机制验证，不用于替换标签或数据。','',
           *table(['Task','触发帧','视觉 site 变化','腕图 MAE 中位 A → B → C','C 达原 RGB 门槛','C 外图 mask 改变','C 持物翻转'],[
               [k,v['n'],v['site_toggled'],' → '.join(fmt(a['p50']) for a in v['wrist']),v['substep_gate'],
                v['substep_mask_changes'],v['substep_held_changes']] for k,v in sorted(task.items())]),'',
           f'可视 site 按实际观察计数 {dict(names)}。旧 restore 调用 synchronize 刷新 MuJoCo 的位姿与接触，'
           '没有在每个归档帧执行 LIBERO 的可视 site 状态更新。只恢复 Task 0 炉圈的红色亮起标记时，'
           '物理位置保持原样，RGB 错误立即下降。','',
           '更普遍的差异来自 20 Hz 控制观测内部的一个 2 ms 物理子步。原数据导出从 env.step 得到 RGB，'
           '而历史 Canonical 读取下一控制状态并显式 forward，刷新到积分后的几何。'
           '回推末个 Euler 子步重现了积分前的相机与场景几何。这个机制同时解释了原始 joint_states 与归档 qpos 相符、'
           '但恢复后的 EEF 与录制 EEF 仍相差不到 1 mm 的现象。','',
           f'在 {len(cases)} 个跨任务诊断帧做 ±1/±2 个 20 Hz 索引对照，腕图最优偏移分布为 {dict(sorted(temporal.items()))}。'
           f'{joint_cases}/{len(cases)} 帧原始关节角与归档 qpos 在 1e-8 rad 内一致。'
           '保持同一 XML 与相机内参就能恢复图像，历史配准路径也没有 resize。'
           '证据没有支持全局改相机标定、全局亮度校正、整帧重索引或真实大幅机械臂错位。','',
           f'在全部触发帧中，方案 C 有 {total["substep_gate"]:,} 帧通过原 RGB 门槛，{total["substep_exact"]:,} 帧双图逐像素相等；'
           f'有 {total["substep_mask_changes"]:,} 帧外图实例 mask 有变化，{total["substep_touch_changes"]:,} 帧目标接触变化，'
           f'{total["substep_held_changes"]:,} 帧双指 held 翻转。说明小量几何时序差仍可能改变离散标签。','',
           '## 原数据可恢复量','',
           '“通过原门槛”列只用 B，要求重现旧误差、同一状态下的坐标与标签复现、动作对齐，并沿用原阈值。'
           '“严格纯视觉”还要求这些原拒收触发帧的子步回推不改变现有离散标签，'
           '夹爪中点和物体位置变化也不得超过原 Canonical 几何复核的数值容差 1e-8 m，归档与录制末端姿态需在数值精度内一致。'
           '“C 的 RGB 门槛”仅表示图像可重现，现有几何标签仍需重新配准。','',
           *table(['范围','旧拒收窗','B 通过原门槛','且回推不改 mask/contact/held','严格纯视觉','C 的 RGB 门槛'],[
               [title,*[windows[k][field] for field in ('denominator','same_state_site_pass_existing_gates',
                  'unchanged_discrete_labels_after_substep','strict_same_geometry','substep_rgb_gate_only')]]
               for k,title in [('all','全量'),('moka_pick','Task 0 摩卡壶 Pick')] + [(str(i),f'Task {i}') for i in range(10)]]),'',
           f'进一步保留旧操作轨迹的画内准入，B 通过原配准门槛的候选还有 '
           f'{windows["all"]["site_pass_with_old_visibility"]:,} 窗，'
           f'严格纯视觉数为 {windows["all"]["strict_pass_with_old_visibility"]:,}。'
           f'使用 B 即双视角逐像素相等的历史拒收窗为 {windows["all"]["same_state_site_bit_exact"]:,}。','',
           '这些是离线归因结果。没有改变旧门槛，没有自动把 B 或 C 组加入训练池。','',
           '## 原始证据','']
    for filename,title in [('rgb_error_cdf.png','双视角干预前后累计误差分布'),
                          ('archived_statistics.json','全量分布与触发超阈值幅度'),
                          ('rejected_frame_union.csv','独立触发帧、窗重叠次数及旧误差'),
                          ('root_cause_summary.json','逐任务汇总'),
                          ('window_recovery_audit.csv','18,423 窗逐条可恢复性'),
                          ('substep/frame_replay.jsonl','全量干预帧记录'),
                          ('paired_witnesses.jsonl','时移与关节对照逐例'),
                          ('对比图索引.md','原图、Canonical 复现、差分与几何叠图')]:
        lines.append(f'- [{title}]({out/filename})')
    (out/'V2_Expert_Canonical_拒收根因审计.md').write_text('\n'.join(lines)+'\n')
    gallery=['# 逐样本双视角对比','',
             '每个样本可在对应目录找到数值原图、重现渲染、可视修正、子步回推和关键点的 .npz。','']
    for r in sorted(cases,key=lambda x:(x['task'],x['episode'],x['frame'])):
        fig=Path(r['figure'])
        assert fig.is_file() and fig.with_suffix('.npz').is_file()
        gallery.append(f'- Task {r["task"]} Demo {r["episode"]} t={r["frame"]} {r["target"]} · '
                       f'[双视角比较]({fig}) · [原始数组]({fig.with_suffix(".npz")})')
    (out/'对比图索引.md').write_text('\n'.join(gallery)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
