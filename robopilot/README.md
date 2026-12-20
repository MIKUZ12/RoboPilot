# RoboPilot · Spatial Execution Plan（SEP）

Motion Condition 描述已下发的空间意图。SEP 以同一计划为参照，在 t+16 和 t+32 预测两个量。

- **未来执行到哪里了？** 每臂一个 Active Entity 槽，表示可监督的 TCP 位置或物体区域。
- **未来还有哪一段空间意图没有完成？** 每个已发布的段各有一个 Remaining Path 槽，按有序几何进度表示剩余路径。

[V3.7 标注规则](../robopilot_v3_7_data/README.md)规定到位保持期监督终点，指令退出后关闭该路径监督。缺少可信物体 Mask 时可单独关闭活动区域监督。未来有效性只参与损失。下文的 V3.5 记录使用当时的完成态定义。

#当前 V3.7 的 RoboTwin 十轮版本与 RoboDojo 混合续训见 [训练手册](../training/README.md)。

## 动作如何读取 SEP

在 [model.py](model.py) 的 joint 模式，每次前向将同一去噪步的 RGB 和 SEP 状态沿通道拼接。世界分支把 48 + 44 个通道共同投影为每个时间位置 120 个 token。首帧的 SEP 固定为零。Motion Injector 在每层注意力前将静态指令加到主视角特征上。动作查询在原生 mutual 联合自注意力中读取世界和动作的键值。每个动作 token 均可访问两个未来时间位置。原生首帧因果约束仍然有效。

每次前向并行预测世界速度和动作速度。推理时更新后的 SEP 从下一次前向开始影响动作。最后一步解码出的 SEP 可供检查，修改最终可视化不会改变已生成的动作。可见性只说明存在信息通路，尚未验证动作对 SEP 的因果依赖。

### V3.7 可选配置

[冻结 VAE 预编码、真实吞吐与使用说明](VAE_CACHE.md)记录了缓存和在线路径的对照实验。V3.7 新训练配置默认读取预编码缓存。

[sep_v37.yaml](sep_v37.yaml) 供新实验使用。启动器通过环境变量 `ROBOPILOT_CONFIG=robopilot/sep_v37.yaml` 选择此配置。默认仍为 V3.5。新配置使用三个 AdamW 参数组。30 个 Motion Injector 投影使用 5e-4，SEP 输入权重、输出权重和输出偏置使用 2e-4，其余可训练参数使用 1e-4。共享输入偏置随基础组更新。开启 `split_sep_projections` 后按通道拆分可训练参数，前向仍使用一次联合卷积和一次联合输出投影。加载新权重时沿用对应 run.json 的模型配置。沿用原采样比例、未启用路径增强，保留单项 masked flow loss。原单组优化器存档应使用原配置恢复。

模型参数 `lambda_sep`、日志 `loss_sep`、推理输出 `future_sep` 均兼容旧 GPM 名称。训练入口接受 `future_sep_target` 和 `future_sep_valid` 及原始数据字段 `future_gpm_target` 和 `future_gpm_valid`。两个损失名指向同一项，总损失只计一次。

## V3.5 第一版模型审查

在 V3.5 的静态实体计划上实现 OpenWAM-α 联合生成。首轮 24 卡正式训练已启动。下方原有无优化器检查与本次实际更新分开报告。尚未评估 Steering 效果。

## V3.5 正式训练

作业 `dojo_run_26121222` 使用本地代码提交 `2acede0`、OpenWAM-α 第 154000 步自包含权重、8×3 张 A800 80GB、优先级 6、ZeRO-2 BF16 和 AdamW。每卡 4，累积 1，固定学习率 1e-4。按 1,856,102 个窗口的规模定义曝光轮次，每轮 19,334 个完整的 96 窗口批次。10 轮共 193,340 步。分层采样会重复或略过部分窗口。

- [sampling.py](sampling.py) 采用 Core 25%、Transition 55%、Conflict 10%、NoGuidance 10%。前两桶各以 10% 比例混入本桶内已出现的左右活动实体组合均匀分布，混合后相对本桶原分布的密度上限为 3。Conflict 仅作原生回放，清空空间条件和 SEP 有效位。所有窗口保留原生语言和动作监督。
- [mlp.sh](mlp.sh) 在三个 worker 上分别启动 torchrun。训练日志、启动信号、配置和 DeepSpeed 状态位于 `runs/<MLP_TASK_ID>/train/`。正常每 5000 步存档并保存最后一步。恢复时用相同 24 卡配置和原输出目录向 `robopilot.train` 传入 `--resume step_XXXXXX`，根据步数恢复采样位置。
- [startup.py](startup.py) 在前 3 步记录更新。第 2 步保存并重新加载完整 DeepSpeed checkpoint，核对 Adam 步数及投影权重，随后完成第 3 步。三次总损失为 1.217837、1.705038、1.593370。所有冻结检查通过。启动结果见 `metrics.jsonl` 前 7 行。
- [check_visibility.py](check_visibility.py) 使用真实窗口，替换去噪器为输入捕获函数。固定噪声并清空未来有效位时，输入不变，仅 SEP 损失归零。

## 审查入口

| 文件 | 建议关注的行为 |
|---|---|
| [config.yaml](config.yaml) | 默认 joint，运动特征宽度 256，8 个注意力头，三项损失系数均为 1 |
| [foundation.py](foundation.py) | 先按官方配置严格加载 Foundation，冻结 VAE 和文本编码器。提供未来模型权重的恢复接口 |
| [spatial.py](spatial.py) | 9 个路径槽、2 个活动实体槽，按相同顺序折叠目标和有效位。只计算有效位置的速度 MSE |
| [motion.py](motion.py) | 路径与参考掩码的共享 CNN、有序关键点、臂别、类型、序号、槽号和引用相等关系。空间注意力和 30 层投影 |
| [model.py](model.py) | 原生投影扩展、MoT 注入、联合损失、单帧条件推理 |
| [train.py](train.py) | 多卡入口。需显式指定输出目录，训练参数取自配置文件 |
| [技术方案](../docs/RoboPilot_V3_3_Refined_Technical_Plan.md) | 方案与 V3.5 数据定义 |

### 条件与监督

模型的训练前向接收 V3.5 **原始样本列表**，先用原生 OpenWAM 预处理视频、提示和本体状态，再按批次补齐空间字段。不要将已经堆叠的字典直接传给模型。Loader 中的 RGB 和 Action Mask 原样保留。语言与引导均不做随机删除。

- 左臂第 i 段从通道 0 向右排列，右臂第 i 段从通道 8 向左排列。索引从 0 开始。两臂活动槽为 9 和 10。超过合计 9 段时报告错误，不截断。
- 静态空间条件通过带位置编码的 8×10 主视角查询融合，沿时间复制，直接注入仅覆盖主视角。在原生 MoT 每层生成 Q/K/V 之前加残差。该操作在原生 checkpoint 重算体外执行。无引导行即使投影训练后也输出零残差。
- SEP 从两个锚点的 11×48×40 软图变为 44×24×20。当前 SEP 固定全零。视频 DiT 以 48+44 通道进行联合去噪，VAE 和原生 80D 动作接口不变。
- 结构性空槽与腕部不加噪。遮挡和尾部的未来有效位只参与损失。已完成的零图正常加噪并监督。每个本地微批按所有有效 SEP 元素的数量归一化。没有有效项时 SEP 损失为零。
- RGB 与 SEP 共享原生视频噪声系数，使用独立噪声。动作独立采样时间。RGB、动作继续使用上游各自的时间加权。SEP 只增加一项不加权的 masked velocity MSE。
- 初始时注入投影和新增输出行均为零。第一轮反向可以更新投影，但不会从零投影向前面的 Motion Encoder 传回非零梯度。空间单测以独立的非零测试投影验证上游梯度。

### 三种模式

| mode | 模型输入 | 世界宽度 |
|---|---|---:|
| native | 原生观测与语言 | 48 |
| motion | 增加静态空间条件 | 48 |
| joint | 在 motion 上联合生成 SEP | 92 |

每种模式单独从未扩展的 Foundation 构建。joint 在内存中修改传入的 DiT，不应把扩展后的同一实例交给其他模式。

## 复现本次检查

在已有独立实验目录运行。依赖 [V3.5 数据和环境](../robopilot_v3_5_data/README.md) 及 OpenWAM-Official/OpenWAM 提交 `74457862cd39f4f0147e99eced627931a5617ed1`。本次在 NVIDIA H20、PyTorch 2.8.0+cu128、BF16 上验证。

```bash
# From the RoboPilot repository root
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/alpha-src:$PWD/robopilot_v3_5_data:$PWD/robopilot_v3_4_data:$PWD/robopilot_v3_3_data"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m robopilot.check_spatial
python -m robopilot.check_vae
python -m robopilot.smoke
```

上面三个入口不构建优化器，不保存权重。后两个需要当前 Foundation 权重目录与可用 GPU。测试使用当前 V3.5 清单的实际行号，重新排序的清单需要替换对应索引。

## 本次检查结果

1. **空间与时间边界**　窗口 0、577、1139、2224、72549、1428763 覆盖两臂长度组合 (3,0)、(1,1)、(0,0)、(2,3)、(3,6)、(9,0)。目标和布尔掩码可逐元素还原。无引导窗口的 32×20 个有效动作元素完整保留。窗口 577 的两个未来锚点都无效，仍保留尾部最后一步的 20 个有效动作元素。
2. **跨计划**　同一条演示的 t=77 和 t=93 都查询真实帧 109。前者的左臂旧计划路径全部为有效零图，后者的新计划有非零剩余路径。t=77 的全部 32 步动作仍有效。
3. **VAE 因果性**　改变首帧后的 8 张图像，3 个 latent 位置的最大绝对变化分别为 0、5.125、5.28125。仅改变最后一组 4 张图像时为 0、0、5.5625。单样本首帧单独编码和 9 帧编码结果一致。批量 2 对批量 1 的首帧最大差异为 0.0234375，平均绝对差为 0.0007442，仅改变批量即可复现。t+16、t+32 是各组末端监督约定。
4. **真实 Foundation**　对窗口 0 和 577 联合检查。初始 motion 与 native 输出一致。joint 与 native 在相同输入下 RGB 和动作预测的最大绝对差均为 0，新增 SEP 输出为零。实际 latent 为 [2,48,3,24,20]，动作 [2,32,80]。
5. **一次反向**　总损失 1.090162，RGB 0.077666，Action 0.034144，SEP 0.978352。新增世界输入和输出行梯度范数分别为 0.061603 和 0.399573。30 个注入投影梯度范数均为有限正值，范围 0.011098 至 0.306134。动作专家有梯度，VAE 和文本编码器无梯度。峰值分配显存 34.58 GiB，不含优化器。
6. **两步联合推理**　只传当前帧、提示、本体状态与静态计划。输出动作 [1,32,80] 和未来 SEP [1,11,2,48,40]，均为有限值，腕部 SEP 恒零。零初始化时 SEP 仍保留起始噪声，不能用本次输出判断跟随能力。

## 后续调用边界

`RoboPilot.generate(observation, steps=20, seed=42)` 返回归一化 80D 动作、RGB latent 和两个锚点的原始软图预测。缺省跳过视频解码。只接受一个当前观测。动作接入真实执行前还需去除空维、按原生训练统计反归一化并转换为控制接口所需坐标。本次没有控制硬件。

当前全量清单 val 为空。最终保存可训练权重和配置，`load_run` 依赖原始 Foundation 恢复冻结组件。上面的离线无更新测试记录于多卡训练之前。视频解码与闭环控制尚未验证。

## Checkpoint 留存

仅保留最新一个已完成步骤的 24 份 ZeRO-2 优化器分片和最近两个已完成步骤的模型权重。只有最新一步支持完整续训。前一步可从 `mp_rank_00_model_states.pt` 读取模型参数。最终导出的 `robopilot.safetensors` 是最后一步的推理格式，单独留存。

[retention.py](retention.py) 通过 `checkpoints/latest` 和 rank 0 在保存屏障后写出的 `metrics.jsonl` 确认步骤。检查最新优化器分片和要保留的权重文件均已写成有效的 ZIP 容器，再按文件名精确清理旧文件。未记录完成的步骤、其他作业、底座、训练日志和指标不会被清理。每次变更写入训练目录的 `retention.jsonl`，当前留存清单见 `retention.json`。

后续启动的训练由 rank 0 在每次正式保存后执行。已经在运行的 `dojo_run_26121222` 未重启，由开发节点的 `/etc/cron.d/jesse-robopilot-dojo_run_26121222` 每分钟调用一次，仅对该作业生效。若该节点重建，需要恢复调度。手动应用相同规则可从当前项目目录运行以下命令。

```bash
python3 robopilot/retention.py runs/dojo_run_26121222/train
```
