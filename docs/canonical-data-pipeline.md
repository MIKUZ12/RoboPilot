# Canonical Train 数据处理流程

本文记录 Wan-RoboMaster 在 LIBERO-10 Train 上实际使用过的数据版本、处理规则和代码入口。主流程是：

```text
原始 Expert 演示 / CF Fork
  → Canonical 时间对齐、同步观测和可重复回放
  → Expert 配准异常审计与 Canonical-Resync
  → V2-Event 物理事件、操作边界、Quality CF
  → V2.1 历史语义继承、多尺度意图、真实 Replay
  → 可验证的最终物理窗和条件索引、候选采样计划
```

历史数据、模型权重、模拟器状态、视频、封存拆分和实验产物存于项目数据目录。这个仓库保存处理代码和可复现步骤。各步骤只使用已封存的 Train allowlist，Val、Test 和已隔离初态不进入处理流程。

## 1. Canonical 同步与时间轴

- Expert 保留原示范动作、XML、状态及其 provenance。CF 从真实 Fork 恢复物理积分状态、OSC 与夹爪控制器、相机及可视 site。同初态的分支以状态指纹、初始 RGB 与 Mask 一致性校验提供配对依据。
- Canonical 的时间单位是控制转移。在 LIBERO-10 Expert 中，Canonical 观测 `obs[t]` 从原始 `states[t+1]` 恢复，Canonical `action[t]` 对应原 HDF5 `actions[t+1]`。统一使用 `obs[t] → action[t] → obs[t+1]`，每个控制步 50 ms。长为 `L` 的监督窗读取 `L+1` 个观察和 `L` 条真实动作。
- 从同一物理快照生成 128×128 外图和腕图、8 维本体状态、指垫 FK、物体与机械臂实例 Mask、Contact/Held。存储相机参数、时间索引和可追溯文件指纹。20 Hz 边界接触记录保留独立语义，物理子步接触证据单独标记。

入口 [原始 Canonical 构建](../tests/build_wan_robomaster_canonical.py)、[仿真状态与控制器恢复](../tests/pilot_wan_robomaster_rebuild.py)、[几何与分割](../tests/wan_robomaster_geometry.py)。

## 2. Expert 配准审计与 Resync

旧版每个 16 步窗口要求 17 帧全部通过配准。门槛为 EEF 三维差 ≤1 mm、外图差 ≤0.35 px、指关节差 ≤1 mm、各视角 RGB MAE ≤1、像素大差比例 ≤2%。大差像素指任一 RGB 通道绝对差大于 12 的像素。

18,423 个历史拒收窗口对应 9,751 个触发帧，主要来自腕图。诊断逐帧复现了旧误差，发现两个原因。Task 0 的炉圈亮起 site 在旧回放里缺少刷新。其余常见差异来自 20 Hz 控制步内部约 2 ms 的物理子步，归档 RGB 和显式 forward 后的状态几何处在该子步的两侧。回推子步可以解释 RGB 差异，同时也会改变部分 Mask、接触和 held 标签。

Canonical-Resync 以归档物理状态为统一基准，恢复可视 site 后 forward，从同一状态重渲染两个视角并重算本体、FK、Mask 和 Contact/Held。20 Hz 状态和动作索引保持原样。442 条 Expert 共 121,805 帧、121,363 条动作转移。原拒收窗口的观察均已同步重建，其中 15,464 个起点通过新事件与路径规则，15,443 个同时保持原对象、操作类别和 Terminal GRIP。其余起点分别记录跨操作边界、失败或证据不足。已同步的 3,399 条 CF 复用原数据和状态恢复协议。

入口 [配准统计](../tests/v2_expert_registration_stats.py)、[逐帧对照](../tests/v2_expert_registration_replay.py)、[Resync 运行器](../tests/run_v2_canonical_resync.sh)、[同步兼容性核查](../tests/v2_canonical_resync_compat.py)、[Resync 索引](../tests/v2_canonical_resync_index.py)。

## 3. V2-Event 操作与 Quality CF

1. **按物理事件切操作。** 稳定夹持和真实脱手以连续证据确认帧为边界；核对实际指宽与命令。2 cm 抬升保留为统计指标。抓稳之后的抬升归入后续持物操作，脱手之后的撤离归入后续空手操作。已核实的持物成功终止可使用 Terminal CLOSE，例如黑书任务。
2. **用完整轨迹定义条件。** Operation 为 `[s,e]`，包含 `obs[s:e+1]` 与 `actions[s:e]`。取真实双指垫的三维中点并投影到固定外图，沿二维弧长采样为 32 点。每点包含 `u/127, v/127, arc_length, tangent_x, tangent_y, endpoint_flag`，对零长度路径有稳定表示。事件版坐标容许每轴 `[-32,159]`，保留有限、正深度的画外投影和原归一化。OBJ 使用当前实例 Mask，空手无目标 MOVE 可以使用零 Mask。意图在同一 Operation 内保持固定。
3. **筛选合法窗口和 CF。** 完整窗要求所有监督步位于对应操作内。CF 同时保留成功交互和合法连续局部运动，允许从已持物或自由运动的 Fork 中段起步。证据不足和失败行为另行保存。低位持物、实际开合、放置支撑和真值谓词分别记录，避免把整体任务谓词当作局部放置唯一证据。经核实的 62 对同初态 CF 配对保留真实 Raw 路径。
4. **冻结原监督基线。** Resync 阶段产生 77,334 个 Expert 完整候选窗。Final v1.1 进一步复核操作质量、支撑证据和持物终止后，封存 76,364 个 Expert 与 66,427 个 Quality CF 完整窗。历史配方使用 Expert 85% 原路径、15% 1–2 px 保守法向增强，CF 使用原路径。路径版本共享原动作和视频监督。

入口 [Event 构建](../tests/v2_event_final_build.py)、[路径处理](../tests/v2_event_final_paths.py)、[CF 目标核查](../tests/v2_event_final_cf_goals.py)、[终止与支撑复核](../tests/v2_event_prescription_review.py)、[Final v1.1 配方与 Manifest](../tests/v2_event_prescription_recipe.py)。

## 4. V2.1 语义继承、Replay 和短窗

- **继承历史语义。** 合法 PICK 对应 GRASP，实际脱手对应 RELEASE，MOVE 按原 OPEN/CLOSE 进入 MOVE_OPEN 或 MOVE_CLOSED。记录 `mode_valid`、`path_valid`、`subtask_valid` 各自的状态。新标签证据不足时可以继续使用旧 Path 和 OBJ 条件。基线 142,791 个历史完整窗全部保留，包括曾被审查标签挂起的 8,850 个合法 PATH 窗。
- **增加局部意图版本。** 保留完整 Operation，从真实连续轨迹构造 16/32/48/64 步局部路径，按物理身份去重。同一真实窗口可以拥有多个条件版本。对 8 个已确认同目标重试，完整保留视频、Proprio、失败闭爪、复位与再抓动作。7 个片段用保留主要结构的简化 Intent Path，1 个继续使用原执行轨迹。只有经过核实的局部语义才提供 SUBTASK，例如旋钮转动。
- **把 Replay 当作真实机器人演示。** 反向数据通过真实 OSC 执行后同步采集。最终版本保留 85 条已验收 Replay，来自 60 个父 Episode。按实际空手、持物、夹爪命令和对象证据复核 Mode、OBJ、Terminal GRIP，路径来自实际执行，文本描述实际抬升、下降、外图左右移动或撤离。完整与局部共 5,268 个 Replay 操作条件，其中 3,798 个有可用 SUBTASK，其余继续使用 PATH。
- **按真实终点提供短监督。** 各操作可取 16/12/8/4 步。短窗仅编码对应的 13/9/5 帧及真实动作。VAE 先编码真实前缀再填充。Video 和 Action FM 的无效位置用纯噪声及零 Loss 权重。下一操作的 GT 和真实剩余长度均不进入条件。
- **采样沿用物理身份。** SQLite 以 `(physical_episode_id, canonical_transition_start, valid_length)` 索引物理窗，单独存放操作、条件路由、路径版本和可用起点范围。采样先确定来源、路由与长度，再选择父 Episode、物理窗与合法条件。同批避免重复父 Episode 和 CF Fork。候选 52/8/4 与 54/8/2 分别完成 128,000 次模拟。两组均为每批 56 PATH、8 SUBTASK，长度 16/12/8/4 的槽位为 56/3/3/2，正式配方仍待锁定。

最终独立物理窗统计：

| 来源 | 16 步 | 12 步 | 8 步 | 4 步 |
| --- | ---: | ---: | ---: | ---: |
| Expert | 81,925 | 1,216 | 1,340 | 1,385 |
| Quality CF | 110,222 | 350 | 419 | 534 |
| Replay | 2,416 | 2,416 | 2,416 | 2,416 |

同个起点、同个长度的 Raw、增强、PATH 和 SUBTASK 共享物理键。覆盖表包含可独立保存的尾窗；实际配方的准入和曝光量以采样配置及日志为准。

入口 [原始多尺度构建](../tests/v21_build_operations.py)、[历史语义继承索引与读取器](../tests/v21_inherit_intent_index.py)、[反向执行](../tests/v21_final_reverse.py)、[重试与 Replay 索引合并](../tests/v21_final_dataset.py)、[Replay 统一标注](../tests/v21_replay_annotations.py)、[固定形状前缀监督](../tests/wan_v2_event_contract.py)、[采样器](../tests/v21_final_sample.py)。

## 5. 加载、复现与验收

代码目录按根目录的 [README](../README.md) 配置 OpenWAM、LIBERO 及 `openwam-libero` 环境。旧版阶段入口有封存审计目录和集群路径依赖。重新生成某一阶段之前应先恢复该阶段的 Train 源清单、父版本 Manifest、仿真资源和审计证据。以下命令用新目录增量构建 Replay 发布版，无需重跑 Canonical 或回放：

```bash
# 在仓库根目录运行。设置为可访问的上版 V2.1 Final Train 发布目录。
export V21_FINAL_PREDECESSOR=/path/to/sealed/v21-final
export V21_RELEASE_NEW=/path/to/independent/v21-replay-release

bash tests/run_vta_tracks.sh tests/v21_replay_annotations.py \
  "$V21_FINAL_PREDECESSOR" "$V21_RELEASE_NEW"

python3 tests/verify_canonical_release.py "$V21_RELEASE_NEW"

bash tests/run_vta_tracks.sh tests/v21_final_sample.py \
  "$V21_RELEASE_NEW" --compare-replay --steps 2000
```

[只读发布校验器](../tests/verify_canonical_release.py)检查 SQLite 和 SHA-256、索引边界、Mode/Terminal GRIP、可用条件及物理窗计数。它仅读发布版的 Manifest 与 SQLite。加载训练条件则使用 `tests/v21_inherit_intent_index.py` 的 `InheritedWindows.load(operation_id, t, length, route)`，其中 `route` 为 `PATH` 或 `SUBTASK`。自动训练和测试集评估均不属于这些命令。

封存数据侧文件名可作为追溯入口。Resync 的 `legacy_18423_recovery.csv` 保存逐窗恢复，Final v1.1 的 `window_7074_disposition.csv` 保存支撑与夹持复核，V2.1 的 `dataset_manifest.json`、`replay_annotation.csv`、`sampling_exposures.csv` 与父 Episode 曝光表保存发布规模和采样证据。
