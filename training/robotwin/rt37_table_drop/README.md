# RoboTwin V3.7 离线降桌重规划

交接积木可以在新桌高生成独立候选。挂杯暂不纳入。此工具只读 Clean 训练示范，在独立目录写入结果。它不启动训练，不改变默认采样器、模型或任务成功判据。训练混入比例为 0。在线降桌仍关闭。

## 已核验的范围

每项取 Clean 的 50 条示范，编号 0–4 用于设计，5–49 用于复核。下表按复核组统计，每行分母包含所有规划失败。后三列仅对通过关节和动作量程检查的候选，分别用原桌原命令、降桌截断命令及降桌重规划命令进行末端控制。相同对照只执行一次。

| 任务 | 下降 | 专家 | 入选 | 原桌 | 截断 | 重规划 |
|---|---:|---|---:|---:|---:|---:|
| 交接积木 | 1 cm | 调整 | 43/45 | 0/43 | 17/43 | 42/43 |
| 交接积木 | 3 cm | 调整 | 43/45 | 0/43 | 8/43 | 43/43 |
| 交接积木 | 1、3 cm | 原生 | 各 0/45 | — | — | — |
| 挂杯 | 1 cm | 原生 | 8/45 | 0/8 | 0/8 | 0/8 |
| 挂杯 | 1 cm | 调整 | 6/45 | 0/6 | 0/6 | 0/6 |
| 挂杯 | 3 cm | 两种 | 各 0/45 | — | — | — |

[逐条结果](cases.csv) 共 360 行，空值表示未进入末端检查。100 个入选候选对应 250 条去重控制轨迹。原桌交接去重后 40/44 达到原生成功判据，额外碰撞筛选使严格合格数为零。挂杯 14 个候选中 13 个达到原生判据，保持时仍有 444–500 步接触手指。不同高度可能复用同一种子。85 条交接通过两阶段检查，尚未整批重建成训练库。这里没有测量学习策略的成功率。

在仓库根目录用 Python 3.11 和 NumPy 可复算表格并执行测试。

```bash
PYTHONPATH=training/robotwin python -m rt37_table_drop summary
python tests/test_rt37_table_drop.py
```

## 单条生成

准备[训练环境和 Clean 清单](../../README.md#复现训练)，包括原版 HDF5、同目录上一级的 `seed.txt`、训练统计、状态和指令。用独立的 [RoboTwin 环境](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4) 提供资产、SAPIEN 3.0.0b1、cuRobo、SciPy、OpenCV、h5py 和可用的 GPU 渲染环境。复用[换灯工具的仿真初始化](../rt37_visual/light_replay.py)，在 A800 上验证。可设置 `ROBOTWIN_OBJECTS` 指向单独的物体资源目录，`SIM_PYTHONPATH` 指向外置 cuRobo。使用默认 Python 检查模式，勿用 `-O`。

```bash
source robopilot_v3_7_data/env.sh
export PYTHONPATH="$PWD/training/robotwin:$PYTHONPATH"
export ROBOTWIN_CLEAN_ROOT=/path/to/dataset-unzip
export ROBOTWIN_PATH=/path/to/RoboTwin
export SIM_PY=/path/to/robotwin-env/bin/python
export OUTPUT=/path/to/new-offline-output
CUDA_VISIBLE_DEVICES=0 python -m rt37_table_drop run "$OUTPUT" \
  --sim-python "$SIM_PY" --task handover_block --episode 5 \
  --drop-mm 30 --expert adjusted --controls --rebuild
```

- 每次调用使用新目录，拒绝覆盖同一候选。支持 `handover_block`、`hanging_mug`，下降 10 或 30 mm，专家 `native` 或 `adjusted`。命令按单条隔离执行，原复核按每组 15 条共用规划器进程。GPU 规划器缓存、初始化和环境可能影响重新生成的路径。以本次检查为准。
- `--controls` 额外执行两组配对对照。去掉该选项仍会执行重规划轨迹的末端检查。截断对照只用于诊断，不产生可选示范。
- 默认只验证轨迹。`--capture` 在通过后重放关节轨迹，核验一致性并保存头部和双腕 RGB、标定、关节与末端状态。`--rebuild` 包括采集，另需仓库根目录下的 SAM2 权重。使用原 V3.7 标注器和光流重建掩码、引导和窗口，逐窗检查动作、视频填充和 SEP 监督。仿真实例掩码单独保存。
- 以候选目录的 `result.json` 为准。`candidate` 表示两阶段检查通过，`rebuilt` 表示完成输入重建。`train_weight` 始终为 0。正常筛除也返回退出码 0。缺少结果、异常退出或仅有中间文件均不可用。目录无自动训练接入。

## 检查方法

[规划与接触检查](protocol.py) 在真实场景中降低桌面。交接仅调整积木局部抓点到 +85 和 −35 mm，挂杯只调整中转高度。原几何、奖励和挂杯世界高度判据保持不变。规划结束后恢复抓点，在原任务上重放保存的关节路径。检查关节限位、正运动学、初始场景和轨迹一致性，以及抓取、交接、释放和承托。物理步长 4 ms。交接最后一次右指接触时积木底面与底座顶部相差不得超过 2 mm，且须在 4 ms 内获得支撑。随后保持 500 步，期间不得有手指接触或额外碰撞，末 100 ms 最大位移 5 mm、最大转角 10°。

[标签转换](labels.py) 使用原 OpenWAM 的 16 维末端姿态、20 维表示和 80 维统一动作，检查所有维度的量程。按 32 步反解并跳过尾部填充，逐步调用原生末端控制器，重复检查接触与稳定性。只有截断对照在归一化前按离开初始位置 5 cm 的距离渐变下移两臂的 Z。平面变换无法恢复悬空物体的视差和遮挡，直接修改归一化后的数值也不等于米制位移。
