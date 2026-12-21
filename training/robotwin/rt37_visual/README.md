# RoboTwin V3.7 训练增强与窗口检查

[训练环境与 Clean 数据构建](../../README.md#robotwin) · [七项增强参数](all_visual.yaml) · [读取器](dataset.py) · [训练入口](../rt37_cos10/train.py) · [CPU 单测](../../../tests/test_rt37_visual.py)

本目录给原有 Clean 训练增加两个可选参数。省略两个参数时沿用历史 ColorJitter 和原有窗口顺序。显式指定 `--visual-config` 时，抽样后、冻结 VAE 编码前用新配方替换一次旧抖动。`--window-schedule` 可以独立使用。模型结构、损失、优化器、推理和评测保持不变。

**建议先用七项增强和原抽样**，固定训练预算与初始化。以下数字来自训练数据重放、仿真和读取检查，尚未用这套配方训练或测量闭环成功率。

## 配置选择

| 文件 | 训练输入 | 用途 |
|---|---|---|
| [all_visual.yaml](all_visual.yaml) | 光度、噪声、模糊、弱 FFT、弱 AdaIN、腕图裁剪与小幅旋转、固定场景换灯 | 首选，需要核验后的三路 RGB 缓存 |
| [online_visual.yaml](online_visual.yaml) | 前六项 | 只使用原始 Clean，便于单独看换灯影响 |
| [extended_visual.yaml](extended_visual.yaml) | 七项加头图几何、色相 ±3°、红蓝分别乘 0.99–1.01 | 单独测量颜色和引导变化 |
| [stress_visual.yaml](stress_visual.yaml) | 宽光度、色相 ±36°、红蓝 0.85–1.15、较强风格与几何 | 压力测试 |

四份配置均关闭翻转、在线降桌和动作偏移。选择七项后，每个窗口以 0.8 概率做增强。其余保留原图。种子、起点索引和全局抽取编号确定参数。每个视角的 9 帧共享几何、光度、噪声图和频谱增益。同一窗口内各相机独立采样，只有灯光在三路同时切换。不会从未来 RGB 取统计量。

| 操作 | 命中窗口增强后的条件概率 | 七项参数 |
|---|---|---|
| 光度 | 每路 100% | 亮度、对比度、饱和度 0.8–1.2，Gamma 0.85–1.15，曝光 ±0.25 档。色相 0，红蓝增益 1 |
| 高斯噪声 | 每路 100% | 标准差 0.03，按 0–1 范围 |
| 高斯模糊 | 每路 30% | 5×5，标准差 0.1–2.0 |
| FFT | 每路 15% | 幅度乘 0.75–1.25，RGB 共享，固定直流并保留相位与共轭对 |
| AdaIN | 每路 15% | 目标均值 0.35–0.65、标准差 0.12–0.24，混合 0.05–0.15 |
| 腕图几何 | 每腕裁剪与旋转各 80% | 线性尺度 0.975–1，旋转 ±2.5° |
| 固定换灯 | 合格示范 25% | 每条示范固定三盏灯，三路同切，整窗使用同一个场景版本 |

先选取原场景或换灯缓存，随后在三个视角内分别做几何、光度、模糊、噪声、AdaIN 和 FFT。按原始 320×240 像素中心构造变换，再映射到训练拼图中的 320×256 头图和两张 160×128 腕图。对比度和 AdaIN 只使用当前帧统计，避免未来信息改变首帧。可用各模块的 `enabled` 分别关闭。若要完全回到历史训练，省略 `--visual-config`。

头图几何会影响运动引导。弱扩展中裁剪和旋转各以 20% 条件概率请求，尺度 0.99–1，旋转 ±1°。[guidance.py](guidance.py) 同步重建参考掩码、稀疏点、路径栅格和未来监督。原本无效的未来目标保留无效状态。依据已给出的引导和输入掩码决定回退，保留其他变换。路径点移出画面、参考保留不足 90% 或路径为空时撤回头图几何。

## 先检查数据

在仓库根目录使用训练环境。CPU 单测需要 PyTorch、NumPy、OpenCV、Pillow 和 PyYAML，无需模型、数据和仿真器。实际读取需要按[原训练流程](../../README.md#复现训练)准备标注、清单、状态、暂存 HDF5 和 OpenWAM 源码。

```bash
python tests/test_rt37_visual.py
python -m unittest discover -s tests -p test_v37_training_release.py

source robopilot_v3_7_data/env.sh
export PYTHONPATH="$PWD/training/robotwin:$PYTHONPATH"
export RP_RT_HDF=/path/to/staged-hdf5
V="$PWD/training/robotwin/rt37_visual"
python -m rt37_visual.check "$V/online_visual.yaml"
```

`check` 验证 176 次实际读取，含首个全局批次、1–32 步尾窗、断点和重复抽取。检查动作、状态、指令、空间监督、掩码和尾帧填充。它不会启动分布式系统、加载权重或执行训练。设置 `--workers 0` 可在当前进程排查读取问题。

## 固定场景换灯

换灯仅增加离线 RGB 文件。沿用原有动作、时间戳、示范和起点权重。渲染使用原始场景种子和已保存的关节路径，关闭新规划。每个时刻暂停物理推进，依次渲染原灯和中性灯，再恢复原灯。每条示范只采样一次灯光，保留环境光、相机和桌高。双鞋任务原本的 −0.1 m 偏置保持原值。五项依赖目录枚举顺序的任务按 `scene_info.json` 还原物体款式。两项放篮任务使用数据里的原生重试。

### 生成缓存

首先用训练环境生成源清单。工作目录用独立绝对路径。输入清单或渲染代码变化后另选目录。

```bash
export LIGHT_ROOT=/path/to/clean-relight
export ROBOTWIN_CLEAN_ROOT=/path/to/dataset-unzip
python -m rt37_visual.relight plan "$LIGHT_ROOT"
```

渲染使用单独的 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4) 仿真环境，需完整资源、CUDA、Vulkan 和光线追踪支持。核验环境使用 Python 3.10、SAPIEN 3.0.0b1、PyTorch 2.4.1+cu124、Warp 1.13、cuRobo 0.7.8、NumPy 1.26.4 和 OpenCV 4.11。沿用原生 32 spp、路径深度 8、OIDN。各 worker 分目录运行，物理由 PhysX CPU 推进，GPU 负责渲染。仅使用可信的官方数据和仿真代码。

Clean 源目录布局为 `<task>/aloha-agilex_clean_50/aloha-agilex_clean_50/`，保留 `seed.txt`、`scene_info.json`、`_traj_data/episode*.pkl` 和 `data/episode*.hdf5`。以下命令在仓库根目录运行。`SIM_PYTHONPATH` 供外置 cuRobo 等模块按需使用。`ROBOTWIN_OBJECTS` 可指定独立的物体资源目录。`ROBOTWIN_RUNTIME_ROOT` 可将仿真临时文件放到节点本地。

```bash
export SIM_PY=/path/to/robotwin-env/bin/python
export ROBOTWIN_PATH=/path/to/RoboTwin
# 先核查少量任务
PYTHONPATH="$PWD/training/robotwin${SIM_PYTHONPATH:+:$SIM_PYTHONPATH}" \
  "$SIM_PY" -m rt37_visual.relight render "$LIGHT_ROOT" \
  --gpus 0 --tasks click_alarmclock lift_pot place_object_stand --ids 0 1
# 在一台 8 卡节点处理全部 50 × 50 条。按实际分配调整 GPU 编号。
PYTHONPATH="$PWD/training/robotwin${SIM_PYTHONPATH:+:$SIM_PYTHONPATH}" \
  "$SIM_PY" -m rt37_visual.relight render "$LIGHT_ROOT" \
  --gpus 0 1 2 3 4 5 6 7 --workers-per-gpu 2 --chunk 5 --ids $(seq 0 49)
```

`--ids` 是每个任务内的零基编号，省略时只处理第 0 条。再次执行会核验已有结果，跳过已通过或已明确拒绝的示范。异常须处理后重试。多机可共用计划和结果目录，给各节点分配互不重叠的编号以及独立的临时目录。完成后回到训练环境建立索引。

```bash
python -m rt37_visual.relight index "$LIGHT_ROOT"
export RT37_RELIGHT_INDEX="$LIGHT_ROOT/results/relight_index.json"
export RT37_RELIGHT_CACHE="$LIGHT_ROOT/relit_v1"
python -m rt37_visual.stage "$V/all_visual.yaml" --workers 8 --decode
python -m rt37_visual.check "$V/all_visual.yaml"
python -m rt37_visual.exposure "$V/all_visual.yaml" --workers 8 --output "$LIGHT_ROOT/exposure.json"
```

`stage` 校验原始清单、缓存长度和 SHA-256，`--decode` 逐张解码。加 `--target /path/to/node-local-lights` 可以先暂存到各节点，再把 `RT37_RELIGHT_CACHE` 指到对应本地目录。所有节点共用同一索引。`exposure` 逐次重放 10 轮增强抽取，输出总体和分任务计数，无需再次渲染。可与 `check` 一样附加 `--window-schedule`。

### 整条示范通过的条件

- 原关节指令按原生逻辑消耗完毕且任务判定成功。末端、关节和相机标定相对源记录的最大绝对差各不超过 1e−5。
- 两次拍摄的实例 ID 逐像素相同，深度绝对差超过 1e−6 的像素为零。JPEG 沿用原始 RGB 数组直接调用 OpenCV 的约定。
- 在每个时刻的每一路，把原灯复放与源 JPEG 对比。0–255 标度上平均绝对误差 ≤2，绝对误差大于 30 的通道值占比 ≤0.2%，每个 16×16 块的平均通道误差 ≤10。换灯与原灯复放的整体平均绝对差至少 0.25。这些阈值用于排查复放偏移。
- 任意一路任意时刻未通过，整条示范沿用原图，仍可执行六项在线变换。未渲染项也使用原图。索引标为合格但文件缺失或校验失败时直接报错。

## 训练窗口

原训练配置使用 OpenWAM-α 第 154,000 步初始化，100% Clean，16 卡 × 每卡 8，种子 350，10 轮共 42,950 步。每窗取 `t, t+4, …, t+32` 九帧，动作从 `t+1` 到 `t+32`。越过结尾时重复最后一帧并屏蔽相应监督。Core、Transition、Conflict、NoGuidance 原配比为 25 / 55 / 10 / 10。

| 重放方案 | 完整 32 步 | 不足 16 步 | 至少一个有效 SEP 监督 | 不同起点 |
|---|---:|---:|---:|---:|
| 原配比 | 80.846% | 14.146% | 58.816% | 537,652 |
| 保护开合并保留挂杯 | 81.346% | 13.646% | 59.291% | 537,652 |

[windows.py](windows.py) 可独立重建第二行的候选方案。保护跨过开合以及开后 24 步、合后 16 步的窗口，固定全部 159,973 次挂杯抽取。在同一示范内按活动臂、运动、阶段延伸和画外点等条件匹配，将 27,488 次短 Core 抽取换成完整、仅末端引导的 Transition，合计变为 24.5 / 55.5 / 10 / 10。保持每条示范预算和全局编号，保留原覆盖的起点。请保留原 `train.yaml` 的分层权重，避免重复改动采样。

```bash
python -m rt37_visual.windows --workers 8 --schedule "$LIGHT_ROOT/guarded.npz"
python -m rt37_visual.check "$V/all_visual.yaml" --window-schedule "$LIGHT_ROOT/guarded.npz"
```

## 如何接入训练

只在决定启动新训练后使用[已有双节点启动器](../../launch.sh)。沿用原训练的分布式变量和节点环境。每台节点先核验本地缓存。首选参数为 `--visual-config "$V/all_visual.yaml"`。只有单独对比候选窗口时再传 `--window-schedule "$LIGHT_ROOT/guarded.npz"`。新作业使用独立输出目录。恢复时保持相同增强配置、索引和抽样设置。运行记录写出实际启用的配方、合格示范数和索引摘要。

## 核验范围

- 固定种子重放 5,497,600 次抽取。4,398,742 次命中增强，1,098,858 次保留原图。换灯请求为 1,099,964 次。实际换灯量取决于本次缓存通过核验的示范，按 `exposure` 结果统计。
- 首批每项任务 5 条，共核验 250 条、55,212 个时刻。239 条通过，159,393 张三路图像可用。11 条因原灯与原始 JPEG 超出误差限制而保留原图。另用发布版独立渲染 3 项任务的 6 条示范，逐帧、逐视角的 9 项数值、通过判定和合格文件摘要均与审计版一致。首批覆盖率不能外推全库。
- 真实输入覆盖六项 176 次，七项、弱扩展与压力检查各 392 次，另在原窗口和替换窗口之间核对断点读取、RGB 与 BF16 输入。统计止于冻结 VAE 的输入。
- 按相同的物体与抽取编号对照，区域平均最高通道领先至少 25 时，在温和光度、噪声和模糊上单独加入 ±36° 色相或 ±15% 红蓝增益，5,456 次观察分别有 226 和 28 次主通道改变。同时加入两者时为 313 次。这里只检查颜色风险。
- 弱扩展头图在 5,497,600 次抽取中请求 1,582,732 次，采用 1,566,888 次。原有 11,518,512 个有效未来监督槽，屏蔽 2,407 个，新增 0 个。两项任务的右手释放附近，弱腕图几何的 3,328 次区域观察中有 23 次投影像素减少超过四分之一。

## 参考与差异

- [CloudRobo-WM 图像增强](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/CloudRobo_WM/posttrain/src/cloudrobo_wm/datasets/robotwin_image_augmentation.py) 和 [PatchWAM 配置](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/PatchWAM/assets/c2r_dr4_resolved.yaml) 提供参数和变换顺序参考。XPolicyLab 仓库采用 [Apache 2.0](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/LICENSE)，[许可证文本](../../../upstream/notices/PrismWAM/licenses/Apache-2.0.txt)。本实现适配 V3.7 分视角布局和训练抽样，调整为首帧统计、较弱风格、共享固定直流的 FFT，并增加标签同步和灯光缓存核验。
- [Noe 空间增强](https://github.com/XPolicyLab/XPolicyLab/blob/2a0e1883a6ba35daf915a7124b548078bae593d8/policy/Noe-0-Preview/vendor/noe_wam/dataloader/wam_datasets/wam_video_space_aug.py) 供几何和桌高风险分析参考。本目录未引入其降桌代码。单平面变换无法恢复架空物体和遮挡，截断 Z 坐标也不能保证接触。若改变桌高，需要分任务离线重规划并重建三机、标签和窗口。
- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1) 负责原始解码与输入布局。[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4) 提供 Clean 采集与仿真协议。代码库不附带原始数据、资产、缓存、轨迹或模型权重。
