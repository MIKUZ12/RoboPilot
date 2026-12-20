# RoboPilot V3.7 训练复现

[OpenWAM-α 在 RoboTwin 上的 Clean2Random 和 Full 微调设置，以及与本轮训练的差异](robotwin/OpenWAM_RoboTwin.md)

| | RoboTwin Clean | RoboDojo 原版 + CF |
|---|---|---|
| 正式入口 | [rt37_cos10](robotwin/rt37_cos10/train.py) | [cf37_recovery](robodojo/cf37_recovery/train.py) |
| 参数文件 | [train.yaml](robotwin/rt37_cos10/train.yaml) | [train.yaml](robodojo/cf37_recovery/train.yaml) |
| 输入 | 50 项 × 50 条 Clean，549,787 个候选窗口 | 原版 3,500 条与 CF 875 条，合计 2,223,303 个候选窗口 |
| 训练规模 | 2 台 A800，各 8 卡，每卡 8，全局 128 | 最后续训段 3 台 H20，各 8 卡，每卡 4，全局 96 |
| 最终权重 | 10 轮，第 42,950 步 | 第 193,340 步 |
| 数据处理 | 抽样后对每段 9 帧做同一组 ColorJitter，在线 VAE | TI2V BF16 预编码，原版与 CF 并池 |
| 可核对记录 | [参数量和引擎](records/robotwin_10ep.json) · [训练曲线](records/robotwin_10ep.csv) | [训练曲线含数据切换位置](records/robodojo.csv) · [恢复分片校验值](robodojo/cf37_recovery/input.json) |

[部署文件大小与 SHA-256](records/weights.json) 可用于选择模型。权重、数据、优化器状态、云端凭据和集群提交模板由运行环境提供。发布版使用相对权重路径，新增通用的共享文件系统启动脚本。保留原来的两套分布式保存模块，默认不启用云对象上传。

## 环境

在项目根目录准备 Python 3.11 虚拟环境 `.venv`，把 [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1) 源码放在 `alpha-src`。OpenWAM-α 的基础模型目录放在 `ckpt/OpenWAM_alpha`，包含 `checkpoint_step_154000.safetensors` 及配套配置。SAM2 模型和处理器放在 `sam2`。历史环境的主要依赖版本列于 [runtime.txt](runtime.txt)。需要完整的原生 OpenWAM、图像与 CUDA 依赖。

训练冻结 VAE 和文本编码器。RoboTwin 共有 6,046,344,832 个可训练参数，Motion Encoder 在基础组。Motion Injector 和 SEP 投影分别使用独立学习率。峰值依次为 1e-4、5e-4、2e-4。RoboTwin 先线性预热 2,147 步，随后余弦衰减到各组峰值的 1%。[调度器](robotwin/rt37_cos10/rates.py) 使用绝对更新编号。[历史六轮版本](robotwin/rt37_b128) 独立保留。

## RoboTwin

用原版 Clean 数据，文件布局为 `<task>/aloha-agilex_clean_50/aloha-agilex_clean_50/data/episode*.hdf5`。标注阶段需要 8 张 GPU。`RP_RT_HDF` 是经校验的 HDF5 暂存目录。已完成以下预处理时可以直接复用清单、标注、状态和暂存文件。

```bash
source robopilot_v3_7_data/env.sh
export ROBOTWIN_CLEAN_ROOT=/path/to/dataset-unzip
export PYTHONPATH="$PWD/training/robotwin:$PYTHONPATH"
export RP_RT_HDF=/path/to/staged-hdf5
mkdir -p robopilot_rt37_shared/{native,annotations,logs,states,manifests,cache,reports}
python -m robopilot_rt37_shared.source
python -m robopilot_rt37_shared.compact
bash robopilot_rt37_shared/annotate.sh
python -m robopilot_rt37_shared.index
python -m rt37_cos10.stage copy
```

每台机器设置相同的 `MASTER_ADDR`、`MASTER_PORT` 和 `RP_RT_HDF`，分别设置 `NODE_RANK=0` 或 `1`。在每个节点执行一次。`JITTER_RGB` 是可选的节点本地逐帧缓存路径，未设置时直接从暂存 HDF5 读取未增强的相机帧。

```bash
bash training/launch.sh robotwin /shared/output/robotwin_10ep
```

## RoboDojo

这条训练曲线覆盖原版阶段、混合阶段及最后的恢复段。最初的 40,000 步用 V3.7 原版，混合从下一步开始。原版构建入口在 [V3.7 数据](../robopilot_v3_7_data/README.md)，CF 增量在 [CF 构建](../robopilot_cf37/README.md)。原始训练入口是 [robopilot/train.py](../robopilot/train.py)。最后一段固定从第 110,000 步的完整 ZeRO 状态恢复，需模型与 24 个优化器分片。每台节点设置前述分布式变量，`NODE_RANK` 取 0 到 2。

```bash
bash training/launch.sh robodojo /shared/output/dojo_resume \
  --resume-from /shared/previous/checkpoints --resume step_110000
```

**历史结果的颜色约定**。CF 的 JPEG 在旧 OpenWAM 路径中出现红蓝通道对调，当前成绩对应旧预编码缓存。复现历史成绩要保留这一条件。新实验应按 [CF 数据卡](https://huggingface.co/datasets/m1ku2/RoboDojo_CF/blob/d74824573413e8d60bd3d352c4f07492ef74c067/README.md) 只修正 CF 路径，并另建受影响的视觉缓存。原始 HDF5 无需修改。

## 核对

```bash
python tests/test_v37_training_release.py
```

此检查比对运行记录中的参数总量、全部 2,161 个日志点的三组学习率、RoboDojo 续训分片数量和末步，以及部署文件清单。它不启动训练。
