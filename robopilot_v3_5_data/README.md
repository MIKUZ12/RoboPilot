# RoboPilot V3.5 · Entity-Level Collaborative Steering

[技术方案](../docs/RoboPilot_V3_3_Refined_Technical_Plan.md) · [全量构建报告](reports/final_report.md) · [任务分布](reports/coverage_by_task.csv) · [质量分层迁移](reports/migration.csv)

本分支交付数据处理代码与汇总说明，不包含原始 RGB、逐帧标注、训练索引、模型权重或预建 Python 环境。所有命令均为数据处理，未启动训练。已有各版产物时可直接使用下方 Loader。

## 从已有资产选择起点

在 RoboPilot 仓库根目录执行 `export PROJECT="$(git rev-parse --show-toplevel)"`。下列路径均以这个根目录为准。Python 环境为 `$PROJECT/.venv`。V3.3 至 V3.5 目录须同级。

1. **只有 Steer-S1 Release**　设置 `D` 为同时包含 `RoboDojo_hdf5_synced/` 和 `sam3_dojo_export/` 的本地目录，设置 `O` 为 OpenWAM-Official/OpenWAM 本地 checkout。按 [V3.3 指南](../robopilot_v3_3_data/README.md) 准备独立环境、`alpha-src`、`sam2`、原生归一化、训练集链接与全量标注。环境审计脚本使用原服务器 Foundation 路径，其他主机须调整该路径。复用同步数据时不要再次同步。
2. **已有 V3.3**　若 `recovery/` 尚无候选清单，先运行下面的三个恢复索引命令。随后按 [V3.4 指南](../robopilot_v3_4_data/README.md) 完成 `build.py` 及之前的步骤。视觉复核结果只适用于对应数据版本。
3. **已有 V3.4**　保留 V3.3 的 `annotations/`、`processing_state/native/`、`manifests/` 和 V3.4 的 `annotations/`、`repairs/`、`manifests/`。直接执行本页末尾的 V3.5 构建命令。
4. **已有 V3.5**　直接读取。批内 K 和 P 都会变化，使用本项目的 `collate`。

```bash
# 在独立环境中构造 V3.4 依赖的恢复索引
cd "$PROJECT/robopilot_v3_3_data"
export PATH="$PROJECT/.venv/bin:$PATH" PYTHONPATH="$PWD"
python recovery/audit_recovery.py
python recovery/details.py
python recovery/package.py --index-only
```

## 当前数据使用方式

在原 worktree 下使用 ../.venv，保留 V3.3 的 native 训练集链接、标定、物体掩码和 V3.4 的修复增量。代码在当前目录可直接运行。换项目导入时将本目录加入 PYTHONPATH。reports/visualizations 中的审计叠图不进入训练。

```bash
cd "$PROJECT/robopilot_v3_5_data"
export PATH="$(realpath ../.venv)/bin:$PATH"
export PYTHONPATH=.:../robopilot_v3_4_data:../robopilot_v3_3_data
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```python
from entity_dataset import EntityDataset, collate
from torch.utils.data import DataLoader
dataset = EntityDataset(split="train")
sample = dataset[0]
batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate)))
```

模型数据接口保留 OpenWAM 原有 video、first_frame_image、prompt、action、action_mask、proprio、proprio_mask、video_mask。使用真实当前帧和状态，视频步长 4，未来 32 步动作。原始语言完整保留。Loader 不随机关闭条件，未配置训练桶权重。collate 只补齐不等长的空间序列，视频仍是原生 PIL 列表。接入网络时须按 OpenWAM 的训练预处理转换图像，并为变长序列实现模型侧编码。

### 空间字段

K 是样本或批次中较长手臂的运动段数，至少为 1。P 是单段最大关键点数。段按发布计划的顺序排列。K 和 P 均随批次变化，绝不按当前进度裁剪。数字 0 填充的区域配套显式有效位。

| 字段 | 单样本尺寸 | 含义 |
|---|---|---|
| entity_types | 2 × K | 0 为无条件或补齐，1 为 EEF，2 为 OBJECT |
| entity_present / plan_present | 2 × K / 2 | 逐段与逐臂有效性 |
| entity_paths / point_present | 2 × K × P × 2 / 2 × K × P | 头视角 320×256 上的有序亚像素点与有效性，保留折返方向 |
| entity_plans | 2 × K × 48 × 40 | 每个实体段一张完整静态空间图，按需光栅化 |
| reference_entities | 2 × K × 256 × 320 | 合法参考帧头相机软掩码 |
| reference_present / reference_ids | 2 × K | 参考有效位和 Episode 内打乱编号的效果标识。0 无参考，仅用于相等关系，不作连续数值输入 |
| future_gpm_target / future_gpm_valid | 2 × 2 × (K+1) × 48 × 40 | 锚点、手臂、按序的 K 张剩余路径与最后一张主导实体图、空间尺寸 |

目标字段只供损失计算。未来锚点为 t+16、t+32。热图仅监督前 32 行。有效且为零表示完成，无效表示缺段、遮挡、投影无效或 Episode 外。每条手臂按起点已发布计划独立查询。进入另一计划后，旧段清零，不提前激活新目标。完成后仍允许监督实际 EEF。共享物体的原始路径与弧长表共用，各臂参与区间独立。只在该臂进入对应段后查询该物体的真实进度，退出时该臂对应段完成。不同手臂参与同一效果时起止时间可不同。

### 文件位置

- manifests/windows.parquet 是唯一窗口索引，键为 episode_uid、t。plan_id 仅在 Episode 内唯一。plan_type 表示所给计划包含的实体集合，MIXED 同时含两种。quality 供采样器使用。
- manifests/plans.parquet 和 segments.parquet 给出模拟发布计划及其有序实体段。issue、finish、until 和 lo、hi 均包含端点。until 包含有证据的末尾静止。annotations/<uid>/conditions.json 仅含静态几何，schedule.json 存发布时间、边界和映射关系。progress.npz 保存逐帧 dense、indices、arc、progress、valid、start。EEF 原始物理轨迹继续引用 V3.3。
- sampling_metadata.parquet 仅用于离线采样和审计。entity 是当前活动实体或完成态，entity_16/32 相对窗口起点的计划。path_valid 是该臂至少一个段有效，remaining 表示至少一个尚未完成的有效路径槽。完整逐像素有效性以动态 Loader 为准。
- 实际夹爪事件、窗口索引、真实阶段、置信度、边界均不拼入当前 RGB 和原生状态。NoGuidance 只用于双臂均无可靠计划的窗口。Conflict 记录风险，仍返回原有条件和有效监督。当前质量分类使用 25% 新意图比例、关键夹爪变化、新物体段起点、未知显著运动与规则置信度。新物体段起点仅为代理，无真实碰撞标签。
- issue_*.png 是发布帧新分割掩码。early.json 和 reports/early_results.json 记录候选与取舍。state/early_jobs.json 为初次合并前筛出的候选，便于复现配对。

## 复现与断点续跑

以下从只有 V3.3 与 V3.4 数据的干净 V3.5 输出目录开始。创建目录后运行。加载已有交付只需上面的 Loader。

```bash
mkdir -p annotations manifests reports/visualizations state
python assemble.py --pilot --refresh
python check_samples.py --pilot
python render.py --pilot
python assemble.py
python early_reference.py --pilot
python early_reference.py
python review.py
python assemble.py
python check_samples.py
python render.py
python summarize.py
python report35.py
```

assemble.py 重用已完成 Episode 的两个分片并原子替换汇总清单。更新了早期掩码时仅重建受影响 Episode。断点续跑重复中断的命令，人工调整构造规则后用 --refresh 重新生成。early_reference.py 复用 early.json，首次分割使用本机 4 张 GPU 及 ../sam2 中的 SAM2.1 tiny 权重。重用已有掩码不需要加载模型。早期参考的候选生成使用第一遍未连接的计划索引，不能从已经合并的索引直接重建同一候选列表。全量索引和检查报告必须在第二次合并后生成。未修改模型和原始资产，未启动训练。
