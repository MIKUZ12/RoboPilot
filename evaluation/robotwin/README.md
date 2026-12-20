# RoboTwin 2.0 · Terra 与 RoboPilot V3.7 协同控制

对照对象为 [上轮冻结 Skills 的结果](../../results/v37/robotwin/frozen/episodes.csv)。本轮 **无练习、无跨局经验、无按成绩重试**。上轮同时采用 Skills 和 WAM 全程执行。本轮同时改变了记忆和接管权限。两轮的配对差反映整个系统的变化，单独的接管增益需要同样不读取 Skills 的 WAM 对照。

## 计分和输入

- `protocol/cases.json` 预先锁定 50 项任务，Clean 和 Randomized 各 5 局，共 500 局。每条记录保留任务、原生种子、原始序号、步数上限和 `unseen` 指令。序号沿用历史种子筛选过程，不能用序号去重。唯一主键是 `mode/task/seed`。
- [原生 RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4) 提供环境、步数上限和终局判据。录入分数只读 `env.eval_success`。超时和执行中止保留在分母。这里使用研究用的每任务 5 个合格种子及允许接管的控制器。
- [场景准备](rt37_jitter_eval/lane.py) 先检查专家可行性，再重置同一种子，比较关节和场景物理量。复位检查、官方专家动作和任务内部状态不进入策略。C2R 的可变默认坐标范围在每次 setup 时独立复制，避免桌面偏移跨场景累加。
- [Terra](rt37_jitter_eval/planner.py) 读取当前头部 RGB、原生指令、静态成功判据源码、双臂公开状态和本局先前命令及执行反馈。每局新建上下文。工具调用关闭，模型为 `gpt-6.1-terra`，reasoning effort 为 `medium`。`planner_context` 只含接口标题，后端要求传入一个目录。没有可加载的技能卡或历史分数。
- [WAM](rt37_jitter_eval/policy.py) 读取三视角 RGB、指令、双臂状态和 [有序 EEF、搬运与参考条件](rt37_jitter_eval/condition.py)。模型固定第 42,950 步。WAM 联合生成 20 个去噪步，按与旧版相同的任务、种子和块序号确定噪声。

## 接管规则

每局第一块只能由 WAM 执行。此后 Terra 每 32 个控制步选择一次。`WAM` 发送或保持图像路径、搬运参考与目标框。`KEYPOSE` 给出 1 到 4 个有序双臂关键位姿。接管使用 [原生 EEF 转换](rt37_jitter_eval/keypose.py)，输入头图坐标与估计高度、世界坐标或相对位移。原生 WXYZ 位姿与指尖中心沿局部 +X 相差 0.12 米。

每步给夹爪中心的平移不超过 12 毫米，旋转不超过 5 度，开度变化不超过 0.1。未指定的机械臂保持上一个目标。一个控制块最多执行 32 步，直接控制消耗原生步数预算。切回 WAM 后要重新给引导。两路命令都经 `take_action(action_type='ee')` 和相同的物理仿真。录像在策略观察之后绘制三路相机、目标框、计划箭头和实测 TCP。

## 环境

1. 按 [训练文档](../../training/README.md) 准备工程根目录的 `.venv`、`alpha-src`、`sam2` 和 `robopilot_rt37_shared/manifests/robotwin_demo_clean_openwam_legacy_stats.npy`。
2. `RT_INSTALL` 下放置上述版本的 `RoboTwin`、配好 SAPIEN 和 cuRobo 的 `sim-env`，以及 `graphics/gl-libraries` 和 `graphics/libvulkan.so.1`。`STEER_S1_ROOT` 指向 [Steer-S1](https://github.com/hanyangyu1021/Steer-S1/tree/e7bda200d3446ea575f9ddee59a0490f0357c496)。仿真只在 A800 上执行。
3. `RP_SUPPORT` 下准备 `runtime/a800/src/curobo`、`assets/objects`、`assets/verified.json`、`assets/fonts/DejaVuSans{,-Bold}.ttf`、`assets/background_texture/unseen` 及 `assets/background_texture/complete.json`。可以用 `build_a800.sh` 构建扩展。背景清单包含 1,000 张 unseen 纹理的 SHA-256。使用 `index_assets.py` 为本地已有的完整资源生成清单。
4. `RP_TRAIN` 为同时含 `run.json`、`complete`、`robopilot.safetensors` 的导出目录。部署文件须与 [权重摘要](../../training/records/weights.json) 匹配。`RP_FOUNDATION` 指向本地 OpenWAM-α 底座。主机需要可以调用 Terra 的已登录 Codex CLI。工作进程无须共享主机的登录文件。

## 执行

所有终端使用相同的绝对路径。`ZR` 是尚不存在的专用共享输出目录。`check` 只检查代码、静态判据和分配逻辑，使用单独的临时工作区。

```bash
export RT_INSTALL=/path/to/robotwin-runtime
export STEER_S1_ROOT=/path/to/Steer-S1
export RP_SUPPORT=/path/to/robotwin-support
export RP_TRAIN=/path/to/robotwin-42950/train
export RP_FOUNDATION=/path/to/OpenWAM_alpha
export ZR=/shared/new-robotwin-eval
ZR="$(mktemp -d)/fixture" bash evaluation/robotwin/run.sh check
bash evaluation/robotwin/run.sh prepare
bash evaluation/robotwin/run.sh host
```

在 A800 工作节点另开终端，每张卡运行一份 `gpu`，分配唯一的三位数编号。最后一项为共享同一 WAM 的仿真进程个数。主机按冻结清单分发，不读取策略成绩来决定场景顺序。

```bash
bash evaluation/robotwin/run.sh gpu rthybrid-001 3
```

`episodes/<case>/` 下保存逐块输入和命令、真实 `trace.npz`、三视角 `replay.mp4` 及 `episode.json`。终局收据在 `receipts/<case>/result.json`。`protocol/source_hashes.json` 提供原始运行文件摘要。公开版本将集群绝对路径和任务提交改为可指定的运行环境，保留控制逻辑与判分代码。预置恢复工具仅用于策略尚未执行的专家初始化异常，不重置已有模型动作的尝试。

### 专家开局异常

启动新的一轮时先固定合格种子。`run.sh reopen` 仅接收在原生专家检查时已退出、没有策略目录及终局收据的种子，归档初始化失败原因，等待其他进程在相同种子上重建仿真。`reopen` 与 `reserve` 针对同一次异常二选一。请勿对已执行动作的场景进行重新派发。

若同一种子在不同进程中连续出现预检异常，可指定原始对照目录 `RTO`，用 `run.sh reserve CASE NUMBER [fresh|SEEDS...]` 预留一个未使用的进程编号，并在新 A800 上运行 `run.sh recheck NUMBER`。缺省使用上轮同任务、同域、紧邻该局且被专家筛除的前序种子。`fresh` 从空仿真进程开始。指定上轮同一仿真进程、同一任务、同一环境配置的前序种子时，按其原始顺序仅调用原生专家做初始化检查。早先 Clean 开发布局若参与仿真初始化，也不会发出任何 Terra 或 WAM 请求。验证进程不会加载任何其他场景的模型动作、规划、复盘或得分。预检完成后对照上轮首帧、公开位姿和相机矩阵，再进入唯一一次策略执行。额外进程执行完该局即退出。

若同一冻结场景已出现至少两次专家预检失败，可在 `reserve CASE NUMBER fresh` 之后、`recheck NUMBER` 之前运行 `run.sh verify-start NUMBER`。该模式在一个进程内最多调用 8 次相同种子的专家检查，一旦合格即停止检查。继续之前要求三路图像与已锁定的上轮输入逐像素相同、场景物理量与相机参数通过复位校验。每次被拒绝的专家启动单独留档。这些检查既不执行 WAM，也不创建 Terra 对话。已有策略目录或分数收据会阻止重新派发。

## 已完成的 500 局与离线复核

[成绩与样例](../../results/v37/robotwin/handoff/README.md) 含全部逐局、逐块记录和双臂轨迹。以下两条命令在仓库根目录运行，不需仿真器、模型或云账号。第二条需要 NumPy。

```bash
python3 evaluation/robotwin/score_handoff.py
python3 results/v37/robotwin/handoff/verify_files.py
```

若拥有两轮原始证据目录（含 `episodes`、`leases`、`receipts`、`protocol` 与 `audit`），还可核验初帧、关键位姿插值、上一块反馈、动作区间和媒体。`RTO` 为上轮原始目录，含 `reports/episodes.csv`。`ZR` 为本轮原始目录。历史文件与原始训练权重均无需修改。渲染需要 Python、SciPy、NumPy、PyAV 和可用的 FFmpeg，浏览器检查另需 Puppeteer Core 及本地 Chromium。

```bash
cd evaluation/robotwin
OUT="$(mktemp -d)"
MEDIA="$(mktemp -d)"
python3 audit_handoff.py --root "$ZR" --previous "$RTO" --folder "$OUT"
python3 export_tcp.py --root "$ZR" --folder "$OUT"
python3 handoff_diagnostics.py --root "$ZR" --previous "$RTO" --folder "$OUT"
python3 handoff_events.py --folder "$OUT" --root "$ZR" --previous "$RTO" --labels ../../results/v37/robotwin/handoff/switch_events.csv
python3 handoff_examples.py --root "$ZR" --previous "$RTO" --cache "$MEDIA" --dest "$OUT"
python3 media_handoff.py --root "$ZR" --previous "$RTO" --folder "$OUT" --cache "$MEDIA"
python3 timing_report.py --folder "$OUT" --cache "$MEDIA"
python3 atlas_handoff.py --root "$ZR" --folder "$OUT" --cache "$MEDIA"
python3 check_embeds.py "$OUT"
CHROME_BIN=/path/to/chrome node check_handoff.mjs "$OUT" "$OUT/checks"
CHROME_BIN=/path/to/chrome node check_examples.mjs "$OUT" "$OUT/checks"
CHROME_BIN=/path/to/chrome node check_timing.mjs "$OUT" "$OUT/checks"
```

`RoboTwin_Terra_Timing.html` 可按理由、时刻和成败筛选每次切入并回看 4 段录像。`RoboTwin_Handoff_Examples.html` 可同步查看三组对照，`index.html` 含全量分数与 16 对新旧录像，`RoboPilot_V37_RoboTwin_Terra_Full.html` 含本轮 500 段，`tasks/<任务名>.html` 各含同任务两轮 20 段。每页的视频均直接嵌入。`score_handoff.py` 仅凭 Git 中的公开表格即可复算配对结果，无法代替对原始仿真证据的核验。
