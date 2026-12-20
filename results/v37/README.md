# RoboPilot V3.7 评测记录

## 本轮 RoboTwin 接管评测

同一版 Clean 权重在 C2C 成功 **195/250（78.0%）**，C2R 成功 **116/250（46.4%）**。 [结果、可下载录像和完整双臂轨迹](robotwin/handoff/README.md) · [本轮逐局](robotwin/handoff/episodes.csv) · [计分复核](../../evaluation/robotwin/score_handoff.py)

每局重新建立上下文，保留本局控制历史，首块 WAM，后续 Terra 可直接给关键位姿。固定 500 个场景各执行一次。上轮使用了冻结 Skills，本轮同时取消 Skills、开放接管。两轮分差无法单独归因于任一改动。

## 历史记录

## 历史 RoboTwin

RoboTwin 以 `env.eval_success` 计分。每次完整执行最终取一个布尔值。下表的 C2C 为 Clean 训练后在 Clean 环境测试，C2R 为相同权重在 Randomized 环境测试。每项 5 个合格种子的实验是缩减预算的研究评测。不同策略使用的控制器、指令、练习条件和样本数见各行。

| 设置 | 成功数 | 记录 |
|---|---:|---|
| 早期 Clean，Terra 引导 | 201/250 | [逐局记录](robotwin/clean_initial/episodes.csv) |
| 6 轮，Clean，Terra 引导 | 203/250 | [与无引导 193/250 及早期模型配对](robotwin/clean_6ep/paired_episodes.csv) |
| 6 轮，Clean，SOL 引导 | 197/250 | [逐场景三组对照](robotwin/sol/by_scene.csv) |
| 10 轮，Clean，先用两个不同场景开发，第三个场景测试 | 46/50 | [开发和终测共 150 局](robotwin/clean_10ep/scenes.csv) |
| 10 轮，逐任务冻结 Skills，C2C | 225/250 | [逐任务](robotwin/frozen/tasks.csv) |
| 同一版冻结 Skills，C2R | 94/250 | [逐局](robotwin/frozen/episodes.csv) |

最后两行各含 50 项任务，每任务 5 局。冻结前另有 103 局 Clean 练习，分别标记为 `practice`，不计入两行分母。输入包含静态成功判据，策略只能用公开观测和实测反馈做决策。可追溯至 [候选种子](robotwin/frozen/candidates.csv) 和 [执行块](robotwin/frozen/decisions.csv)。另存 [跨局记忆尝试](robotwin/online_memory/attempts.csv)、[跟踪误差](robotwin/tracking/tracking.csv) 和 [切换回放](robotwin/switch/switch.csv)。这些分析复用了部分场景，不能相加得到独立评测局数。

## 历史 RoboDojo

单局成功由任务原生判据决定。原生分保留部分进度，和成功率分开统计。所有含练习、允许展示示范或条件重试的结果都标为研究协议。

| 10 项 × 4 布局 | 成功数 | 平均分 |
|---|---:|---:|
| WAM 执行，纯 Skills | 13/40 | 46.50 |
| WAM 执行，可查看训练示范 | 16/40 | 51.63 |
| 允许 Terra 接管，纯 Skills | 17/40 | 52.75 |
| 允许 Terra 接管，可查看训练示范 | 11/40 | 44.75 |

同一读权限下，WAM 与可接管策略共用该布局两次练习的记录。四个测试条件各有 40 局，另有 160 局练习。[逐局表](robodojo/four_way/episodes.csv) · [匹配对照](robodojo/four_way/paired_control.csv) · [接管片段](robodojo/four_way/direct_intervals.csv)

| 42 个任务，各 1 个布局 | 首试 | 计分规则 | 成功数 | 平均分 |
|---|---:|---|---:|---:|
| [WAM 执行](robodojo/wam_42/episodes.csv) | 8/42 | 每项固定第三次 | 5/42 | 20.48 |
| [允许 Terra 接管](robodojo/hybrid_42/episodes.csv) | 9/42 | 达标即停，最多三次 | 13/42 | 38.81 |
| [历史 WAM 回算](robodojo/hybrid_42/tasks.csv) | 8/42 | 后验应用相同停止规则 | 11/42 | 32.62 |

条件重试在成功或得分达到 80 时停止。未成功的高分局仍计失败。42 项接管研究实际执行 104 局，其中一局规划中止，记录保留为未完成。历史回算没有重新执行策略。三行的执行机会与信息不同，无法据此单独估计接管或 Skills 的因果效果。另有 [首次失败重试](robodojo/first_retry/rollouts.csv)、[跨布局评分反馈](robodojo/score_feedback/rollouts.csv) 和 [错误恢复对照](robodojo/recovery/pairs.csv)。

## 复核

在仓库根目录运行 `python results/v37/verify.py`。脚本核验 45 张历史表的文件摘要、行数、计分与停止规则。`archive_manifest.json` 中的 `source_sha256` 指向原始 CSV，`sha256` 对应仓库内的版本。公开表保留计分和控制记录，省去集群作业、私有路径、线程标识和部分长文本字段。原始日志、全量录像和权重单独保存。未将历史技能库作为新策略的输入。
