# RoboPilot

## RoboPilot V3.7 训练与评测

[RoboPilot V3.7 研究思路 · 空间引导、异步推理与短时接管](docs/robopilot-v37-async.md)

[Terra 接管与 WAM 的 500 局结果、录像样例及轨迹](results/v37/robotwin/handoff/README.md)　·　[复核脚本](evaluation/robotwin/score_handoff.py)

[评测代码](evaluation/README.md) · [RoboTwin Terra 接管与 WAM 评测代码](evaluation/robotwin/README.md) · [评测结果总览](results/v37/README.md) · [RoboTwin 上轮冻结 Skills 逐局记录](results/v37/robotwin/frozen/episodes.csv) · [RoboDojo 42 项逐局记录](results/v37/robodojo/hybrid_42/episodes.csv)

[训练入口和复现步骤](training/README.md) · [RoboTwin 10 轮](training/robotwin/rt37_cos10/train.py) · [RoboDojo 原版与 CF 续训](training/robodojo/cf37_recovery/train.py) · [模型文件校验](training/records/weights.json)

## RoboPilot V3.7 · 逐臂短指令与抓持参考

[标注标准、复现和 RefinedDataset](robopilot_v3_7_data/README.md) · [标注配置](robopilot_v3_7_data/configs/grasp.yaml) · [35 项任务覆盖](robopilot_v3_7_data/reports/coverage_by_task.csv) · [静止支撑](robopilot_v3_7_data/reports/hold_summary.json) · [抓持参考退出](robopilot_v3_7_data/reports/reference_summary.json)

保留全部 1,856,102 个原生窗口，其中 1,238,216 个具有有效空间引导。单臂长期静止时结束该臂指令。同一次抓持的后续搬运计划撤下输入参考，保留完整路径和有效的未来实体监督。数据入口为 `dataset37.RefinedDataset`。该段描述早期标注工具。当前 V3.7 训练入口和配置见 [训练复现](training/README.md)。

## RoboPilot V3.6 · 物理抓持与短指令

[V3.6 标注标准、复现与 ReviewedDataset](robopilot_v3_6_data/physical/reviewed/README.md) · [逐段决策](robopilot_v3_6_data/physical/reviewed/reports/decisions.csv) · [35 项任务覆盖](robopilot_v3_6_data/physical/reviewed/reports/coverage.csv)

数据入口独立选择，已有训练配置仍使用原数据版本。

## RoboPilot V3.5 · RoboDojo 实体级运动引导

[技术方案](docs/RoboPilot_V3_3_Refined_Technical_Plan.md) · [数据构建与 Loader 使用](robopilot_v3_5_data/README.md) · [全量统计](robopilot_v3_5_data/reports/final_report.md) · [分任务覆盖率](robopilot_v3_5_data/reports/coverage_by_task.csv)

[第一版模型与审查结果](robopilot/README.md) · [模型配置](robopilot/config.yaml)

本分支提供 V3.3 至 V3.7 的数据处理代码和第一版模型实现，保留 OpenWAM-α 原生视频和动作监督。RGB、标注 Sidecar、训练清单和权重需在本地准备。

## Wan-RoboMaster

Wan-RoboMaster V2 takes a current object mask, an untimed 2D gripper path and a terminal OPEN/CLOSE goal. A robot-video-pretrained Wan backbone predicts dual-view video. A fully trained action expert reads detached video K/V from a partially denoised prefix and predicts 16 control steps. The earlier V0 experiments use a separate frozen inverse dynamics model.

## V2.1 full training

The [V2.1 handover](docs/v2.1-handover.md) covers pinned code and model downloads, copying the sealed Train release, and reproducing or resuming the 8-GPU run.

## V2 training and evaluation

The [10,000-update configuration](configs/wan_robomaster_v2_10000.json) uses eight GPUs and eight windows per device. Video FM and Action FM use the same windows, with separate optimizers. The [operation builder](tests/wan_v2_operations.py), [window sampler](tests/wan_v2_batch.py), [spatial conditioning](tests/wan_v2_spatial.py) and [action initialization](tests/wan_v2_action_init.py) implement the data and model contracts.

On the project cluster, the [formal runner](tests/run_wan_v2_formal.sh) takes an experiment directory containing `candidate_config.json`, the prepared indices, sealed Val plans and preflight evidence. It runs the [release checks](tests/check_wan_v2_release.py) before starting [training](tests/train_wan_v2_spatial.py). The [evaluator](tests/wan_v2_assess.py) implements state-matched A/B/C comparisons and long rollouts. The [Tier 1 evaluator](tests/wan_v2_tier1.py) runs fixed-intent operations. Long rollouts use a simulator-provided object mask and a simulator-assisted operation switch.

## Experiment entry points

The [Canonical data pipeline](docs/canonical-data-pipeline.md) documents the Train-only processing from synchronized Expert and CF records through the V2.1 operation, Replay and sampling indices.

| Component | Source |
| --- | --- |
| Canonical CF replay and synchronized geometry | [Fork reconstruction](tests/build_wan_robomaster_canonical.py), [geometry and masks](tests/wan_robomaster_geometry.py), [expert preparation](tests/prepare_wan_robomaster_expert.py) |
| Window sampling and motion injection | [V0 dataset](tests/wan_robomaster_v0_data.py), [15-layer spatial injector](tests/wan_robomaster_spatial.py) |
| V0 training | [FM trainer](tests/train_wan_robomaster_v0_fm.py), [launch script](tests/run_wan_robomaster_v0_fm.sh) |
| V0.5 post-training | [Trainer](tests/train_wan_robomaster_v05.py), [launch script](tests/run_wan_robomaster_v05.sh) |
| Locked Val and fixed-time evaluation | [Benchmark construction](tests/lock_wan_robomaster_v0_val.py), [rollout and metrics](tests/eval_wan_robomaster_v0_closed.py), [V0.5 evaluation](tests/eval_wan_robomaster_v05.py) |
| Oracle scheduling and 16-step execution | [Scheduler and physical evidence](tests/v05_oracle_trajectory_scheduler.py), [evaluation](tests/eval_v05_oracle_scheduler.py) |
| 8-step execution and paired reporting | [Partial-commit check](tests/diagnose_v05_rh8.py), [rollout](tests/rollout_v05_rh8.py), [parallel runner](tests/run_v05_rh8_parallel.sh), [paired metrics](tests/report_v05_rh8.py) |
| Earlier experiments | [Asymmetric IDM audit](tests/audit_asymmetric_idm_v1.py), [trajectory-token experiments](tests/train_vta_tracks.py), [B1 curriculum](tests/b1_stage2.py) |
| Storage operations | [Watchdog](watchdog/README.md) |

The existing entry points stay together under `tests/`. The experiment scripts import siblings there and the sealed Val evaluator verifies specific source files by path and content. Several scripts reference original on-cluster paths, environment settings and experiment manifests.

## Workspace and upstream code

The original layout places this repository at `<project>/code`, with `envs/openwam-libero`, `dataset`, `ckpt` and `experiments` alongside it. [run_vta_tracks.sh](tests/run_vta_tracks.sh) invokes the project environment and supplies the OpenWAM and LIBERO import paths. Archived checkpoints, recorded conditions, and runtime manifests are external experiment artifacts.

The [upstream lock](upstream/revisions.lock) lists each checkout as directory, full commit ID and repository URL. Wan-RoboMaster uses OpenWAM and LIBERO. The other entries record the baselines and reference implementations in this workspace. For a fresh checkout, restore each dependency at its listed revision before applying its [local patch](upstream/patches). For example, run the following from the root of a **fresh** code checkout to restore OpenWAM and LIBERO:

```bash
set -e
while read -r name rev url; do
  case "$name" in OpenWAM|LIBERO) ;; *) continue ;; esac
  git clone --no-checkout "$url" "$name"
  git -C "$name" checkout --detach "$rev"
  patch_file="$PWD/upstream/patches/$name.patch"
  if test -f "$patch_file"; then
    git -C "$name" apply --check "$patch_file"
    git -C "$name" apply "$patch_file"
  fi
done < upstream/revisions.lock
```

OpenWAM Team, Stanford Vision and Learning Lab (SVL), Stanford University. OpenWAM, version 0.2.0, 2026. [Upstream](https://github.com/OpenWAM/OpenWAM) · [OpenWAM attribution](upstream/notices/OpenWAM/NOTICE) · [PrismWAM license](upstream/notices/PrismWAM/LICENSE).
