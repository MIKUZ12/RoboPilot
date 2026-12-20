# RoboPilot V3.7 · RoboTwin Clean 共享版

十轮模型训练请使用 [在线 RGB 训练入口](../training/README.md)。读取 `$ROBOTWIN_CLEAN_ROOT/<任务>/aloha-agilex_clean_50/aloha-agilex_clean_50/` 下的 HDF5、指令与场景元数据。采用 50 项任务各 50 条，共 552,287 帧。全部用于训练，不含随机化、反事实、空间变换测试用例或 Steer-S1 增强版示范。独立评测需用新场景与种子。

## 预处理和输入

- source.py 检查任务及编号、相机帧数、四元数、动作和 seen 指令，记录逐条文件 SHA-256，调用 OpenWAM Alpha 原生 RoboTwin 统计函数。全部双臂窗口以 (episode_uid, t) 为键。每个起点至少有一个有效的后续动作，共 549,787 个窗口。
- 按 OpenWAM Alpha 原版 RoboTwin EEF20 归一化，映射到 80 维的 0–9 和 34–43 槽。动作保留该版原生 legacy 四元数通道约定。部署要配套相同动作解码。Proprio 取 t，动作取 t+1 至 t+32，尾部重复末帧并屏蔽无效项。每次从本条 seen 文本池中抽取。训练使用 states/ 下的逐条状态，验收时与原生读取逐项比较。
- head_camera、left_camera、right_camera 按原生顺序组成 384×320 画布。9 帧视频，步长 4。缓存阶段无标注覆盖层和颜色增强。VAE 仅来自 OpenWAM_alpha/checkpoint_step_154000.safetensors。每个窗口独立编码，缓存为 [48,3,24,20] bf16，每条记录 138240 字节，偏移为 t × 138240。
- 几何投影单独按 wxyz 和局部 +X 方向 12 cm 夹持中心偏移处理。用内外参投到头部画面。保留最多 25% 画幅的画外几何余量，画外点不作为可见实体。
- 共享原版没有逐帧目标实例掩码。visual.py 从稳定闭爪及实际移动找候选，在闭合前的 RGB 上用接触点附近的方框提示本地 SAM2。jaw.py 用双臂姿态、相机矩阵和机械臂末端近似轮廓剔除夹爪附近的暗色机械臂像素。搬运中每 8 帧重新分割，中间用双向 LK 光流，检查颜色、夹持点邻近和共同运动。同一段至少 3 个方向一致步，余弦大于 0.45，运动一致率至少 65%，最小运动 4 个原图像素。双臂近距离共同闭合及证据不足时回退 EEF。物体标签是二维估计，存在遮挡和误分割风险。实例 ID 只在本次抓持内有效。
- 沿用 V3.7 抓持中心代理，路径使用夹持中心投影。RoboTwin 闭爪停顿较长，接近和搬运配对允许间隔 32 帧，要求末端静止且发令时有参考。每条参考时间不晚于发令。继续按 20 帧撤下长期静止支撑。沿用 V3.7 的 +16/+32 SEP 目标、Core / Transition / Conflict / NoGuidance 分桶和原采样比例。

## 使用

```bash
# Run from the repository root
source robopilot_v3_7_data/env.sh
python - <<'PY'
import torch,yaml
from robopilot_rt37_shared.fast import TrainingRows,WindowSampler,D
from robopilot_rt37_shared.data import collate
from robopilot.spatial import Layout,STATIC
ds=TrainingRows()
s=WindowSampler(ds,yaml.safe_load((D/'settings.yaml').read_text())['sampling'],0,1,4,350)
it=iter(s)
xs=[ds[next(it)] for i in range(4)]
b=collate([{k:x[k] for k in (*STATIC,'future_gpm_target','future_gpm_valid')} for x in xs])
print(len(ds),torch.stack([x['vae_latent'] for x in xs]).shape,Layout.from_present(b['entity_present']).pack(b['future_gpm_target']).shape)
PY
```

## 十轮训练

请按 [训练手册](../training/README.md) 构建标注和索引。十轮训练重新读取 RGB，在线执行统一颜色增强和视频编码。
