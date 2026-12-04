"""Summarize paired Oracle scheduler runs with the original V0.5 scoring."""

from collections import Counter
from pathlib import Path

import numpy as np

import eval_wan_robomaster_v0_closed as ev
from idm_book_data import write_json
from wan_robomaster_v0_data import read, sha


def val(x):
    return '—' if x is None else f'{x:.2f}'


def aggregate(cases, key):
    pairs=[p[key] for p in cases]
    physical=[r for p in cases for r in p[f'{key}_physical']]
    targets=[g for r in physical for g in r['targets'].values()]
    native=[r for p in pairs for r in p['routes']]
    order=[p for p in pairs if p['kind']=='order']
    path=[p for p in pairs if p['kind']=='path']
    def avg(field):
        vals=[t[field] for t in targets if t[field] is not None]
        return float(np.mean(vals)) if vals else None
    return dict(success=sum(r['success'] for r in native),
         order_both=sum(p['both_success'] for p in order),order_flip=sum(p['order_flipped'] for p in order),
         path_both=sum(p['both_success'] for p in path),
         order_single=sum(r['success'] for p in order for r in p['routes']),
         path_single=sum(r['success'] for p in path for r in p['routes']),
         failures=dict(Counter(str(r['stage']) for r in native if not r['success'])),
         first_correct=sum(p['first_target_correct'] for p in physical),
         n_objects=len(targets),stable_lift=sum(t['first_stable_lift'] is not None for t in targets),
         release=sum(t['first_successful_release'] is not None for t in targets),
         final_predicate=sum(t['final_object_predicate'] for t in targets),
         held_carry_controls=sum(t['held_carry_controls'] for t in targets),
         held_carry_entries=sum(t['held_carry_controls']>0 for t in targets),
         held_carry_mean_3d_cm=avg('held_carry_3d_cm'),held_carry_mean_2d_px=avg('held_carry_2d_px'),
         timeout=sum(p['time_out'] for p in physical),
         phase_jumps=sum(p['phase_jump_violations'] for p in physical),
         retry=sum(p['retry_total'] for p in physical),
         reconnect_blocks=sum(p['reanchored_blocks'] for p in physical),
         mean_reconnect_cm=(
            sum(p['mean_reconnect_cm']*p['reanchored_blocks'] for p in physical if p['reanchored_blocks'])/
            sum(p['reanchored_blocks'] for p in physical) if any(p['reanchored_blocks'] for p in physical) else None),
         collision=sum(r['forensics']['collision'] for r in native))


def selected_failure(physical, oracle_schedule, native):
    if native['success']:
        return '完成'
    visited=dict()
    for block in oracle_schedule['blocks']:
        visited.setdefault(block['target'],set()).add(block['stage'])
    for name,row in physical['targets'].items():
        if row['final_object_predicate']:
            continue
        if row['first_stable_lift'] is None:
            if 'grasp' in visited.get(name,set()):
                return '已尝试抓取仍未稳定抬起'
            return '未到达该物体的抓取阶段'
        if 'release' not in visited.get(name,set()):
            return '已抓起，未通过释放区门控'
        return '已到释放阶段，目标谓词失效'
    return '其他未完成'


def summary(base,post,out):
    conditions=ev.lockfile(base)
    prior=read(post/'val_closed_summary.json')
    config=read(out/'sealed_protocol.json')
    assert sha(Path(config['weights']))==config['checkpoint_sha256']
    all_cases=[]
    for c,older in zip(conditions,prior['pairs'],strict=True):
        key=c['kind'],f"{c['task']}_{c['demo']}"
        folder=out.joinpath('val_step2000',*key)
        fixed=out.joinpath('fixed_reconstructed',*key)
        routes=[read(folder/str(i)/'metrics.json') for i in (0,1)]
        adaptive=ev.compare(c,routes)
        phys_fixed=[];phys_now=[];oracle_events=[];failures=[]
        for i,route in enumerate(routes):
            a=read(fixed/str(i)/'scheduler_physics.json')
            b=read(folder/str(i)/'scheduler_physics.json')
            assert a['original_contacts_and_goals_match'] and a['replayed_pad_max_abs_m']<=1.e-8
            phys_fixed.append(a);phys_now.append(b)
            schedule=read(folder/str(i)/'oracle_schedule.json')
            oracle_events.append(schedule['transitions'])
            holds=Counter()
            same=lambda block:(block['target'],block['stage'],block['ref_begin'])
            for previous,current in zip(schedule['blocks'][:-1],schedule['blocks'][1:]):
                if same(previous)==same(current):
                    holds[current['stage']]+=1
            b['stage_no_anchor_advance_blocks']=dict(holds)
            failures.append(selected_failure(b,schedule,route))
        all_cases.append(dict(case=[c['kind'],c['task'],c['demo']],fixed=older,oracle=adaptive,
                              fixed_physical=phys_fixed,oracle_physical=phys_now,
                              oracle_transitions=oracle_events,oracle_failure=failures))
    totals={k:aggregate(all_cases,k) for k in ('fixed','oracle')}
    failure=Counter(v for p in all_cases for v in p['oracle_failure'] if v!='完成')
    write_json('paired_scheduler_summary.json',dict(totals=totals,oracle_first_unfinished_object=dict(failure),cases=all_cases),out)
    fixed,oracle=totals['fixed'],totals['oracle']
    lines=['# V0.5 固定时钟与 Oracle 状态自适应轨迹调度',
           '', '## 摘要','',
           f"同一冻结 V0.5 和 24 条锁定 Val，成功 {fixed['success']}/24 → {oracle['success']}/24。"
           f"完整操作顺序翻转 {fixed['order_flip']}/6 → {oracle['order_flip']}/6。"
           '对照同时改变阶段门控、单调进度匹配与局部重对齐，以下结果归于组合调度。',
           '', '## 实现审计','',
           '训练样本实际运行冻结 Wan VAE 验证。两个审计片段用原保存控制序列重建当前观察、分割与轨迹切片，'
           '逐帧入口 RGB 与原日志比对。分割几何与轨迹张量来自本轮重建；原数据保留不动。'
           '详见 [契约审计报告](contract_audit.md)、[完整 JSON](contract_audit.json) 和 [打印日志](contract_audit.log)。',
           '', '## 控制设置与解释边界','',
           '同一 checkpoint、封存参考轨迹、同初态、种子 173、空文本、CFG 1.0、冻结 A、16 步执行和原总步数上限。'
           '固定时钟的原始闭环直接复用。附加物理量从其保存动作重放提取，已逐控制步校验接触、成功谓词及指垫位置。',
           'Oracle 读取当前指垫、物体 3D、指宽、已发生的真实接触与成功谓词。'
           '抓取阶段包含有限验证抬升。调度仅改 Wan 的轨迹、对象与 Phase 条件，Frozen A 的动作照常执行。',
           '阈值和原路径关键点在首次模型评测前封存。原指标中的轨迹误差仍按固定参考时钟计算。'
           '新增持物误差以真稳定抓起后、处于搬运阶段的帧计算，对该分支的原始搬运子路径做 3D 最近点配准，'
           '先按物体求均值，再对有有效搬运帧的物体取均值。 [锁定规则](sealed_protocol.json)',
           '', '## 汇总','',
           '| 指标 | 固定时钟 | Oracle |','|---|---:|---:|']
    rows=[('单路成功','success','/24'),('双顺序双通','order_both','/6'),('完整顺序翻转','order_flip','/6'),
          ('双路径双通','path_both','/6'),('双顺序单路成功','order_single','/12'),('双路径单路成功','path_single','/12'),
          ('首个接触对象符合目标顺序','first_correct','/24'),('对象稳定抓起','stable_lift',f"/{fixed['n_objects']}"),
          ('对象已释放且谓词成立','release',f"/{fixed['n_objects']}"),('结束时对象谓词成立','final_predicate',f"/{fixed['n_objects']}"),
          ('明显碰撞','collision','/24'),('超时','timeout','/24'),('块边界阶段越级','phase_jumps',''),
          ('退回重试','retry',''),('重对齐块','reconnect_blocks',''),('持物搬运控制步','held_carry_controls','')]
    for label,k,den in rows:
        lines.append(f'| {label} | {fixed[k]}{den} | {oracle[k]}{den} |')
    for stage,label in [('1','未接近'),('2','未抓起或未交互'),('3','搬运偏移或碰撞'),('4','目标区未完成')]:
        lines.append(f"| {label} | {fixed['failures'].get(stage,0)} | {oracle['failures'].get(stage,0)} |")
    lines.append(f"| 持物搬运 3D／2D 误差 cm／px | {val(fixed['held_carry_mean_3d_cm'])}／{val(fixed['held_carry_mean_2d_px'])} | {val(oracle['held_carry_mean_3d_cm'])}／{val(oracle['held_carry_mean_2d_px'])} |")
    lines.append(f"| 重对齐块平均起点偏差 cm | — | {val(oracle['mean_reconnect_cm'])} |")
    lines.extend(('','首个操作对象按最早的目标接触计，同步首次接触及无接触计为未确认正确。'
                 '原顺序翻转判据同时保留，按各目标首次位移达到 2.5 cm 判定。',
                 '', '## 逐对明细','',
                 '| 配对 | 两路结果 | 完整翻转 | 实际最大／平均 3D 分离 cm | 最大 2D 分离 px | 两路原始 2D 误差 px | Oracle 两路阶段块／停留／重试 |',
                 '|---|---|---|---|---|---|---|'))
    for item in all_cases:
        kind,task,demo=item['case']
        a,b=item['fixed'],item['oracle']
        def err(p):
            return '/'.join(val(x['carry_alignment']['mean_2d_px'] if x['carry_alignment'] is not None
                                else x['mean_timed_2d_error_px']) for x in p['routes'])
        def sep(p):
            return f"{val(p['max_separation_3d_cm'])}/{val(p['mean_separation_3d_cm'])}"
        def result(p):
            return '/'.join('成' if x['success'] else str(x['stage']) for x in p['routes'])
        phase=lambda o: '/'.join(str(o['stage_blocks'].get(k,0)) for k in ('approach','grasp','carry','release'))
        entry='；'.join(f"{phase(o)}／{sum(o['stage_no_anchor_advance_blocks'].values())}／{o['retry_total']}"
                       for o in item['oracle_physical'])
        flip=f"{'是' if a['order_flipped'] else '否'} → {'是' if b['order_flipped'] else '否'}" if kind=='order' else '—'
        lines.append(f"| {kind} {task}/{demo} | {result(a)} → {result(b)} | {flip} | {sep(a)} → {sep(b)} | "
                     f"{val(a['max_separation_2d_px'])} → {val(b['max_separation_2d_px'])} | "
                     f"{err(a)} → {err(b)} | {entry} |")
    lines.extend(('', '失败阶段沿用 1–4。阶段块数依次为 approach / grasp / carry / release。'
            '停留计为相邻两块目标、阶段与参考锚点均相同。逐阶段重试记录、起点偏差与每个对象的真实抓起及释放状态均保存在 [配对明细 JSON](paired_scheduler_summary.json)。',
            '', '## 剩余故障','',
            '按每条失败中首个最终谓词未成的操作对象统计。'))
    for key,n in failure.items():
        lines.append(f'- {key}，{n} 条。')
    lines.extend(('', '## 双视角证据',''))
    for p in all_cases:
        kind,task,demo=p['case']
        links=[]
        for r in p['oracle']['routes']:
            folder=Path(r['generated_video']).parent.relative_to(out)
            i=r['route']
            links.append(f'[路 {i} 拼图]({folder}/scheduler_dual_view.jpg) · [执行]({folder}/real_dual_view.mp4) · [调度]({folder}/oracle_schedule.json)')
        lines.append(f'- {kind} {task}/{demo}。'+' ／ '.join(links))
    lines.extend(('', '评测只使用锁定 Val。Oracle 接触状态用于隔离条件调度失步，结果适用于该特权状态对照。',''))
    (out/'report.md').write_text('\n'.join(lines))
    print('ORACLE_DONE',totals,dict(failure),flush=True)
