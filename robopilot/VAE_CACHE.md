# V3.7 冻结 VAE 预编码

本实验使用 OpenWAM-α 的 WanVideoVAE38 和 checkpoint_step_154000 权重。Video DiT、Action Expert、Proprio Encoder、Motion Encoder 和 Motion Injector 全参数训练，冻结 VAE 和文本编码器。预编码只替换训练时的图像解码和 VAE 前向。评估和部署仍读实时相机。

## 缓存

- 每条示范仅解码一次原始 RGB 序列，逐帧使用原生三视角拼接。训练起点 t 取 t 到 t+32 之间间隔 4 的九帧，越界索引使用最后一帧。每个窗口独立执行因果 VAE，避免长视频编码后切片改变起点上下文。
- 每个 episode_uid 对应一个 BF16 文件。起点 t 对应偏移 t × 138,240 字节，存储形状为 [48,3,24,20]。第一个时间位置作为 TI2V 当前观测。只缓存干净 RGB latent，噪声、SEP、语言和原生姿态动作仍按训练样本处理。
- 存储按窗口读取，分片写到临时文件后原子替换。复跑相同设置会跳过尺寸完整的分片。若更换像素预处理、图像增强、VAE、来源数据或采样定义，先切换缓存目录。当前实现不支持训练时 RGB 随机增强。
- [WING 的预编码工具](https://github.com/MIKUZ12/WING_code/blob/main/scripts/precompute_vae_latents.py) 与[随机读缓存](https://github.com/MIKUZ12/WING_code/blob/main/src/wing/datasets/lerobot/vae_latent_cache.py)提供了固定记录索引的参考。[UniWAVE 分片构建](https://github.com/joshmiao/UniWAVE/blob/main/scripts/data/precompute.py)提供了按分片恢复的参考。本实现使用 RoboPilot 的 episode_uid 和原生 t，不依赖训练采样顺序。

## 复现

在工程根目录运行，先执行 `source robopilot_v3_7_data/env.sh`。缓存路径为 `robopilot_v3_7_data/cache/wan22-step154000-384x320-bf16-b4/`。

```bash
mkdir -p runs/sep-vae
python -m robopilot.preencode --pilot
python -m robopilot.bench_cache
# 单机 8 卡示例。多机时 VAE_NODES 取总节点数，VAE_NODE 为各自的 0 起始编号。
VAE_NODES=1 VAE_NODE=0 VAE_RUN=encode-local bash robopilot/run_vae.sh
python -m robopilot.cache_report
```

训练配置 `robopilot/sep_v37.yaml` 使用 `preencoded: true`。在三台八卡 MLP worker 上设置 `ROBOPILOT_CONFIG=robopilot/sep_v37.yaml` 后执行 `bash robopilot/mlp.sh`。关闭缓存时将该选项改为 false。旧训练默认配置不变。

## 测量范围

H20，BF16，每卡 4 个真实样本，夹笔、盖积木、投币和折衣。交替执行缓存与在线编码，预热后各计 12 个批次。计入 DataLoader 等待、文本编码、模型前向与反向。没有计算多卡通信或优化器更新时间。

| 单批均值（秒） | 取样 | 准备 | 前向与反向 | 合计 |
|---|---:|---:|---:|---:|
| 在线 | 0.044 | 0.489 | 0.764 | 1.297 |
| 预编码 | 0.012 | 0.214 | 0.775 | 1.001 |

实测吞吐提升 29.6%，单批时间减少 22.8%。同批位置的 VAE 输出逐值一致。调换在线样本在四个批位置的顺序，BF16 最大绝对差可到 0.046875。预编码为各窗口固定了一个批位置，随机训练时与另一位置在线编码的值可能略有差异。已用相同噪声和对齐的批位置对比各项损失。
