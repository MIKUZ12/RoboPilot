# RoboPilot Experiment 0

本目录在独立 worktree 内验证 Steer-S1 的 Future KV 注入、梯度和局部技能。原生权重从现有 checkpoint 目录加载。本轮只进行推理与反传测量，未创建训练 checkpoint。

## 报告与 Steer-S1 补丁

下载 [独立 HTML 报告](artifacts/Experiment-0.html)，在浏览器中打开即可播放内嵌视频。[指标快照](artifacts/results-summary.json) 记录 H20 干预、梯度和 A800 物理回放、Oracle 结果。

在独立 Steer-S1 checkout 的上游基线 `e7bda20` 应用 [补丁](steer-s1-exp0.patch)，并把本目录的 Python 和 shell 脚本复制到对应的 `experiments/robopilot_exp0/`。下面的命令使用实验原工作区路径、checkpoint 与 RoboDojo 环境。原始轨迹、专家数据与权重由实验工作区提供。

## 复现模型实验

在 worktree 根目录执行。命令各占单张 H20，可以分开运行。

```bash
py=/ML-vePFS/novel_rd/jesse/envs/steer-s1-libero/bin/python
export PYTHONPATH="$PWD"
export IMAGEIO_FFMPEG_EXE=/ML-vePFS/novel_rd/jesse/experiments/steer-s1-robodojo-terra-csKRn3tc/bin/ffmpeg
CUDA_VISIBLE_DEVICES=0 "$py" -u -m experiments.robopilot_exp0.inference --case drawer
CUDA_VISIBLE_DEVICES=1 "$py" -u -m experiments.robopilot_exp0.inference --case sort --quick
CUDA_VISIBLE_DEVICES=1 "$py" -u -m experiments.robopilot_exp0.inference --case drawer --ckpt Steer-S1-Pretrain --quick
CUDA_VISIBLE_DEVICES=3 "$py" -u -m experiments.robopilot_exp0.deployment
CUDA_VISIBLE_DEVICES=5 "$py" -u -m experiments.robopilot_exp0.gradient
"$py" -m experiments.robopilot_exp0.report
```

RoboDojo checkpoint 为 `Steer-S1-RoboDojo/checkpoint_step_54390.safetensors`，Pretrain 为 `Steer-S1-Pretrain/checkpoint_step_13208.safetensors`。固定观察、文字、框与粗轨迹保存在每个输入的 `input.json`，三路原始 RGB、必要元数据和源目录说明均放在 `../inputs/replay`。初始噪声 seed 为 42，SFMI 固定 seed 为 701。每个干预的精确层、步骤、实际残差与原 K/V RMS 记录在相应 JSON，最终动作及视频 latent 保存在 NPZ。Future Video 与 Action 同为 10 步，失活时保持原生方法。官方复现入口见 [Steer-S1 POSTTRAIN](https://github.com/hanyangyu1021/Steer-S1/blob/main/docs/POSTTRAIN.md)。

梯度需要两条公开 HDF5 专家 episode 以及对应 SAM3 标注。已缓存输入见实验目录 `inputs`。若需重建，在同一个 worktree 执行以下脚本，文件保持官方布局。

```bash
base=https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data/resolve/master/robodojo
for task in organize_table classify_objects; do
  for rel in "RoboDojo_hdf5_synced/$task/arx_x5/data/episode_0000000.hdf5" \
             "sam3_dojo_export/$task/arx_x5/annotations/episode_0000000.json"; do
    dst="../inputs/robodojo/$rel"
    mkdir -p "$(dirname "$dst")"
    curl -fL --retry 3 "$base/$rel" -o "$dst"
  done
done
(cd ../inputs && sha256sum -c SHA256SUMS)
```

`gradient.py` 使用原生训练分支和 loss。每次用固定噪声重复 forward，再分别对 Action、Video 分项调用 `autograd.grad`。两次 forward 都保留动作与视频 token。训练 reader 的随机视觉增强在该测量关闭。

## 复现 A800 评测

A800 分批运行单卡作业。YAML 和作业日志位于 `../oracle_worker/a800-measured` 、`../oracle_worker/replay-a800-measured` 与 `../oracle_worker/drawer-usd-a800`。使用队列允许的优先级，本次提交和升级到 9 均受平台权限限制，允许档位为 2、4、6。

```bash
mlp ml_task submit --conf ../oracle_worker/a800-measured/mlp.yaml --priority 6
mlp ml_task submit --conf ../oracle_worker/replay-a800-measured/mlp.yaml --priority 6
mlp ml_task submit --conf ../oracle_worker/drawer-usd-a800/mlp.yaml --priority 6
```

在具有对应 Isaac Sim、RoboDojo 资产和 A800 driver 的机器也可以直接启动：

```bash
EXP0_ATTEMPT=local-a800 bash experiments/robopilot_exp0/oracle_worker.sh \
  drawer_near garage_pick mouse_pick garage_hold garage_release drawer_far
EXP0_ATTEMPT=local-replay bash experiments/robopilot_exp0/oracle_worker.sh \
  replay_baseline replay_repeat replay_kv replay_sfmi
EXP0_ATTEMPT=local-drawer bash experiments/robopilot_exp0/oracle_worker.sh drawer_near_usd drawer_far_usd
```

Oracle 只改布局 02 的局部起点并记录独立指标。批量作业用不同虚拟 seed ID 去重，实际都映射到同一个 SHA256 校验过的布局 02。对照 `drawer_far` 使用同一语言和原生 reset。摆件和鼠标使用从该布局历史录像量出的位姿作 IK 参照。持握与释放条件先执行真实物理夹取与稳定抬升。柜体复测用 USD 三角网格将标注 ROI 反投影到柜体表面。静态柜体的代理评价是局部接近和邻近夹爪闭合。固定噪声回放读 H20 输出的 32 步动作块，比较实际 Isaac TCP 与夹爪位移，属于开环回放。测量结果使用 `results/oracle/*/measurement.json`，原任务的整理桌面 reward 只供原生 runner 结束流程。

HTML 输出为 `../Experiment-0.html`。图片和视频嵌在 HTML 文件内，可以下载单个文件离线播放。原始 MP4 和实验附件的链接依赖相邻的 `report_assets`、`results`、`Steer-S1` 和日志目录。Git 分支中的 `artifacts/` 保存报告和指标快照。
