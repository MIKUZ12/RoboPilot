# RoboDojo CF875 · RoboPilot V3.7

根目录为 `robopilot_cf37`。供分发的目录是 release，训练直接读取 source 中的原始 HDF5。所有编号均采用 combined 的 100–124，原始训练集的 0–99 保持不变。分发包不依赖服务器软链接。保留原指令、条件、配对、执行结果和物理状态。各分片内保留同名任务目录和相对 manifest。配对不完整，采集时复用部分专家控制与场景几何，未加入独立测试轨迹。避免使用重叠布局评价泛化。

## 历史权重的数据约定

本目录保留 RoboDojo 第 193,340 步所用的加载逻辑。原版与 CF 的存储颜色顺序存在差异。复现历史成绩时须保留旧的 CF 解码路径。新训练若使用相同的 OpenWAM 解码器，请按 [RoboDojo_CF 的颜色说明](https://huggingface.co/datasets/m1ku2/RoboDojo_CF/blob/d74824573413e8d60bd3d352c4f07492ef74c067/README.md) 单独修正 CF，并重新生成受影响的视觉缓存。原版样本保持原样。

## 数据构造

使用采集工程的 episodes.csv，不扫描候选池。物理记录比 RGB 早一个动作步，按 `physics_after_action[t-1]` 对应 `state[t]` 及 `vision[t]`，第 0 帧无实测物体记录。位姿、接触事件和分割筛选只用于离线处理。OpenWAM 继续从实际 EEF 生成原生 80 维动作，复用原校准和归一化。保留所有 n−1 个窗口及原生尾部处理。

在 events.py 中按实例测量 TCP 与物体的三维共运动。沿用 0.86 的夹持边界、1 mm 运动步、至少 3 个运动步、方向余弦高于 0.45、至少 65% 支持和至少 8 原图像素的运动。至少要求物体每步运动 0.8 mm 才计共运动，普通搬运的物体原点与夹持点间距不超过 95 mm，区间极差不超过 30 mm。试管的原点距夹持点约 96 mm，允许间距至 120 mm，同时要求极差不超过 8 mm。推 T 和键盘按物体真实中心轨迹处理，接触点可离中心 165 mm。相互冲突的实例、空手动作、按键、折衣和木琴用 EEF 表达。折衣使用两臂独立运动段，击键使用实际事件拆分。传送带的搬运要求抬升，接近另发 EEF。约束用于本次仿真数据，没有宣称通用于真实机器人。

刚性搬运的 OBJECT 点取观测到的夹持中心，保留其来源。连续抓持只在首个计划使用可信参考，配对 EEF → OBJECT 只取接近发布当帧或更早的分割。独立搬运没有可信参考时保留路径，关闭对应分割损失。物体三维位姿、关节、未来标志均不作为额外条件。SAM2 在当前帧的局部区域使用物理位置提示，按可见表面调整试管、笔等的提示位置。颜色、前景占比和外观一致性约束仅影响 Mask，局部遮挡仍可能导致边缘错误。未用未来 RGB 补齐条件或缺失 Mask。短计划和静止退役沿用 V3.7，长保持最多保留到达后的 20 帧。

画外关键点沿用每边额外 25% 的范围，限稳定相机、正深度和有限投影。在 320×256 原坐标系向 Motion Encoder 输入完整有序点，按原始几何弧长计算剩余路径。热图仍仅在主视角栅格渲染，完全在画外的后缀关闭路径监督，画外 EEF 或没有可信分割时关闭活动实体监督，保留原生视频和动作损失。reports/index.html 的外侧虚线仅供审查。原 V3.7 数据维持既有标注。

## 复现

在仓库根目录执行以下命令。分割使用设备 6 和 7。VAE 独立运行示例占用 8 张空闲卡，按已完成文件续跑。当前执行的 VAE 按 14 份分配到本地 8 张卡，顺序为 8–13、6–7、0–5。不同分配方式不要并发写同一缓存。

```bash
source robopilot_v3_7_data/env.sh
python robopilot_cf37/stage.py
python robopilot_cf37/package.py
bash robopilot_cf37/segment.sh 875
bash robopilot_cf37/encode.sh 0 8 8
python -m robopilot_cf37.index
python -m robopilot_cf37.draw
python -m robopilot_cf37.smoke --all
```

manifests 下的 episodes、segments、windows 和 sampling_metadata 为增量。data.TrainingRows 先读原始 1,856,102 个窗口，再读增量 367,201 个。训练按合并后的采样桶和双臂组合抽取，保留 25% Core、55% Transition、10% Conflict 和 10% NoGuidance。分桶改变实际来源比例。Conflict 保留原生语言、视频和动作。未加入配对损失和额外任务重权。

[模型训练与历史检查点说明](../training/README.md)
