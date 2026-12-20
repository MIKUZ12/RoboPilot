# RoboPilot 评测入口

当前 RoboTwin 入口是 **[Terra 接管 + WAM 单次评测](robotwin/README.md)**。每局独立开启，保留本局已发生的观测和动作。启动器只加载 `robotwin/`，不会读取 `archive/` 下的历史评测代码或任何过去的技能库。

[所有已发布的成绩与分母](../results/v37/README.md) · [训练设置与权重标识](../training/README.md)

## 历史评测代码

`archive` 是与旧成绩对应的策略、仿真适配、输入构建和计分代码。保留历史研究协议，便于复核当时的数字。没有发布跨局经验库、演示数据、账户文件、云端授权地址、资源队列模板、模型文件或原始服务日志。不要直接将这些历史流程应用到当前单次协议。

| 目录 | 对应内容 |
|---|---|
| [robotwin_frozen](archive/robotwin_frozen) | 上轮练习后冻结的逐任务引导，含仿真隔离、控制器、计分和分配 |
| [dojo_first](archive/dojo_first) 和 [dojo_scores](archive/dojo_scores) | 首次失败重试及分数反馈实验 |
| [dojo_recovery](archive/dojo_recovery) | 两版失败恢复机制 |
| [dojo_four_way](archive/dojo_four_way) | 查看示范的权限和接管权限四组对照 |
| [dojo_wam42](archive/dojo_wam42) | 固定第三次终测的 42 项 WAM 执行 |
| [dojo_hybrid42](archive/dojo_hybrid42) | 42 项允许接管，成功或高分即停 |
| [dojo_episode_history](archive/dojo_episode_history) | 局内历史模块、测试与小型离线回放样例，未参与上述历史计分 |

## 检查 RoboDojo

以 `dojo_hybrid42` 为例，`src/terra37.py` 决定发给 WAM 的条件或直接关键点，`src/keypose37.py` 在原生 ARX 机械臂坐标系中插值。`src/recorder37.py` 记录控制命令、实测和图像，`src/sim37.py` 连接原生仿真。`src/check37.py` 校验终局文件，`host/score_review.py` 负责停止规则及历史复盘。RoboTwin 的双臂 EEF 约定不同，两个关键点转换器分开实现。

代码基于 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13)、[Steer-S1](https://github.com/hanyangyu1021/Steer-S1/tree/e7bda200d3446ea575f9ddee59a0490f0357c496) 和 [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1)。仿真使用 A800。旧执行器还依赖原生资产、Isaac Sim、相应版本的客户端、独立评测目录和规划后端。原作业的启动脚本需要这些集群环境才能重新执行。

- `RP_RUN` 是隔离的实验工作目录，包含所选协议的 `design.json`、`src/`、`materials/`，以及将 `prompts/controller.md` 复制到 `robodojo-visual-wam/SKILL.md` 的静态输入格式。`RP_TRAIN` 是 193,340 步导出目录。
- `RP_WORKSPACE`、`RP_PROJECT`、`RP_ISAAC_SUPPORT`、`STEER_S1_ROOT`、`ROBODOJO_PATH` 分别指定工作区、项目、Isaac 运行依赖及两个源码仓库。规划客户端由 `CODEX_BIN` 与 `GPT_CODEX_AUTH_HOME` 配置。账户目录应独立保存在私有位置。
- 对每个完成的旧尝试，主机运行相应 `host/score_review.py` 处理已核验的记录。部分历史目录保留专用的主机/工作节点布局。`source_hashes.json` 保存原始文件摘要，公开副本已改为使用环境路径，并省去私有作业标识和集群调度。
- 复算成绩仅需 `python results/v37/verify.py`。复算不调用机器人，不需要再次规划。

## 局内历史离线验证

样例保存一次时刻上的命令与实测、图像和规划输出。`executed=false` 表示建议未在仿真中执行。需要本工程的 Python 环境及 pytest，在项目根目录运行。

```bash
export STEER_S1_ROOT=/path/to/Steer-S1
export DP=/path/to/RoboDojo
source robopilot_v3_7_data/env.sh
cd evaluation/archive/dojo_episode_history
export PYTHONPATH="$PWD:$STEER_S1_ROOT:$DP:$DP/XPolicyLab:$PYTHONPATH"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q test_history.py
```
