"""Publish Canonical-Resync v1 manifest, synchronization audit and coverage report."""
import argparse
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np
from PIL import Image, ImageDraw

from v2_canonical_resync import VIEWS, digest
from v2_canonical_resync_index import PHASE1
from canonical_report_drawing import label
from wan_v2_event_contract import RESYNC_OBSERVATION
from wan_v2_train_geometry import INDEX


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |',
            *['| ' + ' | '.join(map(str,row)) + ' |' for row in rows]]


def audit_images(out):
    imgs=[]
    for task,ep,t,obj in ((0,0,125,'moka_pot_1'),(7,0,230,'white_yellow_mug_1'),(9,4,163,'black_book_1')):
        r=read(out/'expert'/f'{task}_{ep}.json')['record']
        dst=out/'figures'/f'Task_{task}_Demo_{ep}_t{t}_同步对照.jpg'
        canvas=Image.new('RGB',(1072,362),'#152238')
        pen=ImageDraw.Draw(canvas)
        with h5py.File(r['path'],'r') as sync,h5py.File(r['raw'],'r') as raw:
            frame=min(t,len(sync['proprio'])-1)
            d=raw[f'data/demo_{ep}/obs']
            j=sync['names'].asstr()[:].tolist().index(obj)
            mask=np.unpackbits(sync['mask_bits'][frame,j+1],axis=-1,count=128).astype(bool)
            p=sync['finger_pad_uv'][frame]
            mid=sync['arm_uv'][frame]
            old=[d[v][frame][::-1] for v in VIEWS]
            new=[sync[v][frame] for v in VIEWS]
        label(pen,(12,9),f'Train Task {task} / Demo {ep} obs {frame}  |  历史画面与新版本画面单独展示',23,'white')
        choices=[('原 HDF5 外图',old[0]),('原 HDF5 腕图',old[1]),
                 ('Resync 外图与新标签',new[0]),('Resync 腕图',new[1])]
        for i,(title,view) in enumerate(choices):
            p0=12+i*265
            label(pen,(p0,48),title,19,'white')
            view=view.copy()
            if i==2:
                view[mask]=(.48*view[mask]+.52*np.array([40,217,140])).astype(np.uint8)
            canvas.paste(Image.fromarray(view).resize((256,256),Image.Resampling.NEAREST),(p0,76))
            if i==2:
                for px,color in zip((*p,mid),('#65cfff','#ffc47d','white'),strict=True):
                    if np.isfinite(px).all() and ((px>=0)&(px<=127)).all():
                        u,v=np.rint(px*2+[p0,76]).astype(int)
                        pen.ellipse((u-4,v-4,u+4,v+4),outline=color,width=2)
        label(pen,(12,340),'绿色为新目标 Mask。三个圆点为两指垫及三维中点。',17,'#ddedff')
        canvas.save(dst,quality=92)
        imgs.append(dict(task=task,episode=ep,frame=frame,path=str(dst)))
    return imgs


def main(out):
    stats=read(out/'summary.json')
    audit=read(out/'cf_runtime_sync_audit.json')
    pilot=read(out/'pilot_complete.json')
    transition=read(out/'transition_recheck.json')
    (out/'figures').mkdir(exist_ok=True)
    figures=audit_images(out)
    change=stats['changes']
    live=audit['live_runtime_train_steps']
    frame_mae=np.asarray([r['rgb_mae'] for r in live])
    result=[
        '# Canonical-Resync Expert v1','',
        '本版本由 Train 的归档物理状态重建。Canonical Action 和 obs/action 时间索引逐条保留。'
        '旧版 RGB 注册阈值、原文件、历史 Val、CF 数据和模型权重保持原样。','',
        '## 生成与核验','',
        f'先验证全部 10 个任务的 10 条代表性 Episode，共 {pilot["frames"]:,} 帧。'
        '逐帧还原归档 states[t+1]，计算 LIBERO 可视 site 并同步 forward。'
        '每帧的双视角 RGB、Proprio、FK、Segmentation、Contact 和 Held 都从同一次状态还原取得。'
        '按非顺序重新还原选定帧，图像、几何与标签逐元素复现。新数据加载器只取新 HDF5 的图像。','',
        f'完整构建 **{stats["episodes"]} 条 Episode、{change["frames"]:,} 帧、{change["transitions"]:,} 条动作转移**。'
        '所有状态索引与动作索引保持 t+1。相邻状态间隔为 50 ms，所有动作和原 Canonical 文件逐元素一致。'
        f'归档机器人关节与录制最大差 {change["max_raw_joint_difference_rad"]:.6g} rad，'
        f'新 Proprio 的 FK 指垫与仿真指垫投影最大差 {change["fk_pad_error_px_max"]:.4f} px。','',
        f'对 {transition["probes"]} 个控制转移进行了独立重置后的小型诊断。'
        f'同索引动作的下一帧 EEF 误差中位 {transition["same_index_median_mm"]:.3f} mm、'
        f'最大 {transition["same_index_max_mm"]:.3f} mm，'
        f'对照使用前一条动作的中位误差 {transition["minus_one_median_mm"]:.3f} mm。'
        '历史 Expert 未保存完整 OSC、夹爪伺服及求解器热启动历史。'
        '这些误差反映从局部快照复现控制转移的误差，数据重建使用原归档后续状态。','',
        f'重新计算接触与双指 Held 后，相比历史 Canonical 的标签位差异为 '
        f'Contact **{change["touch_changes"]:,}**、Held **{change["held_changes"]:,}**；'
        f'外图实例分割有 **{change["mask_changed_frames"]:,}** 帧变化，'
        f'刷新了任务可视 site 的有 **{change["site_active_frames"]:,}** 帧。'
        f'V2-Event 夹持、释放和原生终止事件已从新标签重算。'
        f'有 {change["native_positive_terminal"]:,} 条 Expert 的归档终止状态通过原生谓词复核，'
        f'其中黑书仍被夹持且原生目标成立的终止段有 {stats["goals_held_book"]} 个。','',
        '## 18,423 个历史拒收窗','',
        *table(['口径','数量'],[
            ['历史 Canonical 拒收窗',stats['legacy_rejected']],
            ['原 17 帧和 16 条动作均已同步重建',stats['verified_trigger_windows']],
            ['通过新 V2-Event 后仍有完整候选，起始索引相同',stats['recovered_full_complete']],
            ['完整候选且对象、操作类别和 Terminal GRIP 相同',stats['recovered_same_intent']]]),'',
        '按原帧起点检查新事件边界、[-32,159] 路径限制及操作质量。'
        '同语义计数允许 Operation 边界和完整 Global Path 随观测重新构造。','',
        *table(['逐窗判定','窗数'],sorted(stats['recovery_disposition'].items())),'',
        '## 专家候选池与重点操作','',
        f'重建后 **{stats["ops_with_full"]:,} 个操作段提供 {stats["full16"]:,} 个完整 16 步窗**。'
        f'相较 Phase 1 的 {stats["phase1_full16"]:,} 个完整窗，'
        f'按原始 Episode 和起点新增 {stats["gains_vs_phase1"]:,}、移除 {stats["losses_vs_phase1"]:,}。'
        f'4/8/12 步尾部候选分别为 {stats["tail_candidates"]["4"]:,} / {stats["tail_candidates"]["8"]:,} / '
        f'{stats["tail_candidates"]["12"]:,}，继续隔离。','',
        *table(['重点操作','旧 V2 完整窗','Phase 1 完整窗','Resync 完整窗','历史拒收','原起点恢复','同语义恢复'],[
            [f'Task {r["task"]} · {r["object"]} · {r["operation"]}',r['v2_windows'],r['phase1_windows'],
             r['resync_complete_windows'],r['historical_rejected_windows'],r['restored_full_same_start'],
             r['restored_full_same_intent']] for r in stats['sample_task_rows']]),'',
        '黑书的 5 个历史拒收窗均已同步，仍属于结果未知的操作段。新黑书池的增量来自其他窗口。','',
        '## CF 与历史 Runtime 核对','',
        f'从 10 个 Train 任务各取 1 条归档 CF，沿原流程以 seed 173 建场，恢复已保存的 integration state 和 site_rgba。'
        f'{audit["cf_original_seeded_reset_all_checks"]}/{len(audit["cf_original_seeded_reset_frames"])} 帧的双图、本体、'
        'FK 中点、对象位姿、Mask 和接触均通过归档复现检查。'
        f'只用序列化 XML 建场时 {audit["cf_all_stored_contract_checks"]}/{len(audit["cf_frozen_snapshot_frames"])} '
        '通过，复现还依赖原场景初始化。历史 CF 已在真实控制步后 synchronize 并同状态采集。'
        'CF 额外存有 controller，用于继续 fork。','',
        f'另在 4 个 Train 场景连续执行真实动作，取 {len(live)} 个 Runtime 步。'
        f'直接消费 env.step 返回的图像，与同一控制步 forward 后重渲染相比有 '
        f'{audit["runtime_rgb_not_exact"]}/{len(live)} 步像素不同。'
        f'外图 / 腕图 RGB MAE 中位 {np.median(frame_mae[:,0]):.4f} / {np.median(frame_mae[:,1]):.4f}，'
        f'腕图最大 {frame_mae[:,1].max():.4f}。'
        f'单步 EEF 最大差 {max(r["eef_shift_mm"] for r in live):.4f} mm，'
        f'有 {sum(r["mask_changed_pixels"]>0 for r in live)} 步 Oracle Mask 像素发生变化。'
        '历史 Runtime 的接触诊断还按 25 个物理子步汇总，Expert/CF 的 Contact/Held 使用同步边界快照。'
        '本对照仅取自 Train，未改历史 Runtime 或 Val 协议。','',
        '## 文件','',
    ]
    for file,text in [
        ('manifest.json','版本、来源与 SHA-256'),
        ('expert_sources.jsonl','442 条新 Episode 存储路径及逐条哈希'),
        ('full16_candidate_index.jsonl.gz','完整 16 步 V2-Event 专家候选索引'),
        ('tails_quarantined.jsonl.gz','隔离的 4/8/12 步尾窗索引'),
        ('legacy_18423_recovery.csv','18,423 个历史拒收窗逐条复查'),
        ('expert_coverage_by_task_object_operation.csv','任务 × 物体 × 操作覆盖'),
        ('expert_state_and_contact_validation.csv','物理、动作与接触核查'),
        ('expert_recomputed_events_by_task.csv','重算的夹持、释放与终止事件'),
        ('cf_runtime_sync_audit.json','CF 与实际 Runtime 同步对照'),
        ('transition_recheck.json','独立重置的控制转移探针'),
    ]:
        result.append(f'- [{text}]({out/file})')
    result += [f'- [Task {fig["task"]} 的 RGB、FK 与 Mask 示例]({fig["path"]})' for fig in figures]
    (out/'Canonical_Resync_Expert_报告.md').write_text('\n'.join(result)+'\n')
    root=Path(__file__).resolve().parent
    scripts=('v2_canonical_resync.py','v2_canonical_resync_gate.py','v2_canonical_resync_index.py',
             'v2_canonical_resync_compat.py','v2_canonical_resync_transition.py','v2_canonical_resync_report.py',
             'run_v2_canonical_resync.sh','v2_event_data.py','wan_v2_event_contract.py')
    records=sum(1 for _ in (out/'expert_sources.jsonl').open())
    assert records==stats['episodes']==442
    manifest=dict(version='Canonical-Resync Expert v1',split='Train Expert only',observation_contract=RESYNC_OBSERVATION,
                  historical_train_index=str(INDEX),historical_train_sha256=digest(INDEX),
                  phase1_manifest=str(PHASE1/'manifest.json'),phase1_sha256=digest(PHASE1/'manifest.json'),
                  source_records=records,data_root=str(out/'expert'),data_artifacts=(out/'expert_sources.jsonl').name,
                  full16_candidate_count=stats['full16'],tail_candidates=stats['tail_candidates'],
                  tails_enabled=False,recovery_enabled=False,training_started=False,cf_modified=False,
                  val_modified=False,observation_to_archive='t+1',action_to_archive='t+1',
                  base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root.parent,text=True).strip(),
                  scripts={name:digest(root/name) for name in scripts},
                  outputs={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'
                           and p.suffix in ('.json','.jsonl','.csv','.gz','.md')},
                  figures=figures)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
