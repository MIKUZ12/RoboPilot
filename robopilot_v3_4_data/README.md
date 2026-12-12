# RoboPilot V3.4 统一空间引导数据

从当前目录执行，使用同一 worktree 内的 ../.venv、../robopilot_v3_3_data 和其已有 recovery、原生 Reader、训练集链接、归一化和标注。使用原始同步 HDF5，只写本目录。未启动训练。

```bash
cd /ML-vePFS/novel_rd/jesse/experiments/robopilot-v3.3-data-engine/robopilot_v3_4_data
export PATH="$(realpath ../.venv)/bin:$PATH" PYTHONPATH=.:../robopilot_v3_3_data
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p annotations manifests reports/visualizations repairs state
python recover.py
python repair.py
python inspect_repairs.py
# 本批次人工判读结果在 configs/visual_review.json，未明确 accept 的效果不升级
python merge.py
python build.py
python examples.py
python report.py
python publish.py
```

recover.py 按 annotations/<uid>/candidates.json 续跑，repair.py 按 state/<uid>.repair.json 续跑。后者首次生成使用四张 GPU 和 V3.3 SAM2.1 tiny。已有修复结果可以从 merge.py 开始。若修改规则，请只移除受影响的 V3.4 缓存并重算。--refine-fold 只针对已有的叠衣候选，merge.py --taps 仅在敲击路径几何变化且排程不变时使用。各清单在临时文件写完后替换。未修改 V3.3、原始 HDF5、基础模型或 Reader。普通调用不需要 SAM。

## 使用

```python
from loader import UnifiedDataset
ds = UnifiedDataset(split='train', language_dropout=False, replay_as_base=True)
sample = ds[0]
```

默认 replay_as_base=False 便于逐行审计已分配的计划，包含 Replay 中标注仍成立的手臂。训练只使用 Core 和 Transition 的引导时设置 True，所有 Replay 仅用原始语言和原生监督，条件与 GPM 有效性关闭。采样器直接读 windows.parquet 的 quality 和左右类型，不把它们连同审计字段作为标签送入模型。按显式 split 过滤，使用原生 OpenWAM 拼图和批处理方式。未预设三桶混采比例。

- windows.parquet 与 sampling_metadata.parquet 共用唯一键 (episode_uid, t)，顺序对齐。后者只用于抽样与审计。t 为真实当前帧，动作覆盖 t+1 至 t+32，视频从 t 起每四帧一次，尾部遵循原生补齐。gpm_valid_16 和 gpm_valid_32 为头视角的 8 个通道有效位。phase_16、phase_32 始终相对输入计划。new_object_contact 是未提供的下一交互起点代理，无碰撞真值。unknown_ratio 为无计划且处于运动或闭合的比例。置信度是规则打分，不是校准概率。
- interactions.parquet 一行一个单臂计划。schedule.json 区间均含端点，issue 为模拟发布时间，start/end 为物理证据区间，post_end 是路径末尾，until 包含静止保持。conditions.json 仅存新增或修订的静态几何和引用。progress.npz 的前缀为 plan_id 加 pre、object、post 或 eef，dense、indices、arc、progress、valid、start 保存逐帧几何与稀疏对应。修复的物体增量在 repairs 下。保留 V3.3 未改的路径、参考掩码、物体和 EEF 数据。
- 原生键 video、first_frame_image、prompt、action、action_mask、proprio、proprio_mask、video_mask。语言弱化可传入 YAML 中的 language_dropout 字典，默认按配置执行。仅双臂条件齐全、任务在白名单的 Core 生效。含 B 时保留操作语义，其他情况保留原始提示。
- guidance_type 是左、右两个字符串 collaborative、eef_only 或 none。plan_present 和 reference_present 各 [2]，path_present 为 [2,3]，reference_entities 为 [2,256,320] 的头视角参考掩码。complete_plan 是 [6,48,40]。每臂依次为接近、真实物体、撤离，B 仅第一个槽存整段 TCP，C 全无。输入不带真实阶段、时间、未来计划或进度。
- future_gpm_target 与 future_gpm_valid 均为 [2,8,48,40]，依次 t+16、t+32，每臂三个剩余路径和一个当前实体，腕部无监督。B 的实体为实际 EEF。有效且清零表示路径完成，缺失条件、无法观测及超出原始序列的位置无效。GPM 永远查输入的计划。短敲击可能在两个锚点前完成，保留底层逐帧进度。
- 可视化位于 reports/visualizations。左图是完整静态条件在首帧头相机上的审计叠图。每个未来时刻按左右臂分两排，N/A 表示无监督，done 表示有效的零剩余量。图像不参与训练。
