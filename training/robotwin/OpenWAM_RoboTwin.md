# RoboTwin 2.0 · OpenWAM-α 官方微调与 RoboPilot V3.7 对照

两轮 RoboPilot 评测都使用同一个 V3.7 权重。本轮只改变评测策略，没有重训。

## 训练数据与预算

| 项目 | OpenWAM-α Clean2Random | OpenWAM-α Full | RoboPilot V3.7 |
|---|---:|---:|---:|
| Clean 示范数 | 2,500 | 2,500 | 2,500 |
| Randomized 示范数 | 0 | 25,000 | 0 |
| 数据字段 | clean_50 | both | 原版 Clean |
| Epoch | 5 | 5 | 10 |
| 单卡 batch | 4 | 4 | 8 |
| 梯度累积 | 1 | 1 | 1 |
| 全局 batch | 256 | 256 | 128 |
| 优化器更新 | 10,740 | 118,655 | 42,950 |
| 窗口抽取总次数，含重复 | 2,749,440 | 30,375,680 | 5,497,600 |
| ColorJitter | 开 | 关 | 开 |

示范数、全局 batch 和轮数见 [OpenWAM 论文第 4 节与附录 B.2 的表 10](https://www.researchgate.net/publication/414115282_OpenWAM_An_Open_Modular_Exploration_Towards_Systematic_World-Action_Model_Pretraining)。单卡 batch 来自 [Clean2Random 的发布配置](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random/blob/main/config.yaml) 和 [Full 的发布配置](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full/blob/main/config.yaml)。[训练配置的字段说明](https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/train.yaml) 将 batch_size 定义为每 GPU 数量，因此按论文与配置推算，两版微调都是 64 路数据并行。论文表 9 的 128 卡和约七天是底座预训练的预算，未给出两版 RoboTwin 微调各自的墙钟时间。

窗口抽取次数用步数乘全局 batch 计算。它包含重复采样，不能当成独立示范数或每个唯一窗口的实际曝光频次。相对 Clean2Random，我们的更新次数约 4 倍，样本抽取次数约 2 倍。模型结构、采样分布和评测系统均有差异，不能据此判断哪个已经收敛。

## 官方发布权重的训练配置

- 使用 Wan2.2-TI2V-5B 与独立 Action DiT，通过联合自注意力相互可见。视频掩码为 first_frame_causal，保留本体状态。冻结 VAE 和文本编码器，视频与动作分支共同更新，损失权重各 1，视频和动作的 flow shift 均为 5。
- 采用 AdamW，峰值学习率 1e-4，β 为 0.9 和 0.95，权重衰减 0.01，最大梯度范数 1。预热比例 5%，余弦衰减到 1e-6。BF16，ZeRO-2，未分别覆盖视频和动作的学习率。
- ALOHA-AgileX 双臂末端执行器坐标，原始有效 20 维映射到统一的 80 维动作与 80 维状态，使用 min-max 归一化。滑窗 33 帧，窗口步幅 1，视频步幅 4，实际 9 帧，32 步动作。头部与两个腕相机组合为高 384、宽 320 的图像。Clean2Random 使用亮度、对比度、饱和度各 0.2、色相 0 的 ColorJitter。Full 关闭该增强。[RoboTwin 数据字段和映射](https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/dataloader/robotwin.yaml)
- 仓库通用示例默认使用 both 和关闭增强，复现 Clean2Random 要看对应发布权重。核对时两份配置文件 SHA-256 分别为 `03a5eb39765a2011579bc91585e9e87b2a40c0d28f3648960d1da316a981760a` 与 `d69c342a2d7e67dbb44058b20bfd0b0e986e8885b9462f7c7e85f8658fb822b0`。两份权重文件名的最终步数分别为 10740 和 118655。
- [RoboPilot 实训配置](https://github.com/MIKUZ12/RoboPilot/blob/main/training/robotwin/rt37_cos10/train.yaml) 使用同样的峰值基础学习率、预热比例、余弦衰减下限和 Clean 颜色增强，另设 Motion Injector 学习率 5e-4、SEP 投影 2e-4，Motion Encoder 在基础组。采样包含动作阶段与引导类别分配。窗口总数与均匀采样不能直接等同。

## 评测时应该和哪一列比

[官方结果表与评测协议](https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/robotwin/README.md#4-results) 中的 Clean2Random 是仅用 Clean 微调的实验名称。OpenWAM-α 的 Clean 为 89.4%，Randomized 为 48.7%，官方给出的两域平均值为 69.0%。C2R 单项应参考 48.7%。Full 已使用随机环境示范，其 Randomized 93.46% 不能用作仅 Clean 微调的泛化对照。

官方每任务每种环境 100 局，部署采用 10 步同步去噪、DiT 速度缓存和编译。本轮每任务每种环境 5 局，WAM 采用 20 步生成，Terra 拥有局内历史和关键位姿接管权限。没有逐种子配对，不据此判断模型间的统计优势。
