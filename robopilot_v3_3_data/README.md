# RoboPilot V3.3 数据引擎

在本目录使用 `../.venv/bin/python`。训练索引是 `manifests/windows.parquet`，原始 RGB 在用户提供的同步 HDF5 中。不要在原始目录启动自动归一化或二次同步。

## 复现

上游 RoboPilot 为 `9c076a121a16fa79176b2e2fbed1230d40224f84`，OpenWAM-Official/OpenWAM 为 `74457862cd39f4f0147e99eced627931a5617ed1`。使用本地 OpenWAM-alpha 的独立 checkout。服务器上已有完整环境和 SAM2 权重时跳过安装。新环境可复用本机 torch 2.8.0 的独立副本，见 reuse.sh，也可以直接运行 setup.sh。environment.txt 是实测依赖清单。

```bash
cd /ML-vePFS/novel_rd/jesse/experiments/robopilot-v3.3-data-engine/robopilot_v3_3_data
export PATH="$(realpath ../.venv)/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash setup.sh
bash sam_weights.sh
python env.py
WORKERS=84 python audit.py
python native.py
bash pilot.sh
python windows.py pilot
python visuals.py
python gates.py
bash full.sh
python report.py
python supplement.py
python delivery.py
```

视觉检查记录位于 reports/pilot_visualizations/review.json。更换数据时需对新画面重新检查，不能沿用旧记录。当前数据已抽查。使用 `bash checked.sh` 可在审计与原生统计完成后连续执行代表样本、检查、全量和汇总。使用 `python launch.py run 'bash checked.sh'` 启动独立后台作业，`bash waitjob.sh run` 等待退出。

- 断点续跑使用 `bash full.sh && python report.py`。单条重试使用 `python process.py full --uid stack_blocks__episode_0000000 --workers 1`。随后用 `python windows.py full && python report.py` 更新汇总。
- 支持固定源版本、规则和阶段修订的恢复。成功时将同一文件系统内的临时目录改名，单条状态见 processing_state。已成功提取的视觉资产与阶段生成分开复用。若替换数据发布版，请使用新的输出目录，避免沿用旧审计缓存。
- 处理只用同步示范树，按相对路径和文件名匹配。清单中 train 为所有合格演示，val 为空。官方评测不在此树中。Reader 自身的 split 不隔离 Episode。processing_state/native 是从训练清单建立的只读源文件链接树，供原生扫描。统计在 manifests/robodojo_normalization_stats.npy 中，基于原生实际状态和未来状态。不同数据根重建链接时使用独立输出目录。
- `reports/pilot_visualizations/<uid>/` 中的 head、eef、objects 视频仅用于审计。左图表示发布的完整计划，右图上、下各四列为 +16、+32 的左右臂 GPM。NA 表示无监督。原生画面和所有审计叠加层分开。无计划的帧不构造虚拟路径。

## 数据接口

```python
from dataset import CollaborativeDataset
dataset = CollaborativeDataset(split="train")
sample = dataset[0]
```

`video` 是 9 张 PIL RGB 画面，`first_frame_image` 是第一张组成的列表。原生输入为当帧图像和 [1,80] proprio，未来视频及 [32,80] action 属于监督。三种原生 mask 原样保留。左臂对应 0–9，右臂 34–43。语言遵循原生格式化，源指令保留在 episodes.parquet。配置指定的核心任务可联合替换语言，其他任务保留操作语义和原指令。采样权重由 windows.py 写入清单，可在修改 YAML 后重新执行窗口汇总，默认均为 1。

|字段|形状|用途|
|---|---|---|
|complete_plan|6 × 48 × 40|完整条件，依次为左、右臂的接近、物体、撤离|
|plan_present|2|哪些手臂收到计划|
|phase_present|2 × 3|计划包含的路径类型，无当前阶段|
|reference_entities|2 × 256 × 320|发布时或之前的目标掩码，主视角|
|future_gpm_target|2 × 8 × 48 × 40|仅监督，每只手臂三条剩余路径和活动实体|
|future_gpm_valid|2 × 8 × 48 × 40|逐像素有效位，腕部、未知、缺少计划或越界时为假|

每个样本只从窗口起点决定计划，锚点查询固定已发布 ID。进度取有序稠密几何弧长，并按保留折点的原始序号映射到简化折线。已完成路径的监督是有效零值，无引导时 mask 为假。锚点遵循当前提议，未验证 VAE 时间映射。左右臂可以共用一个 effect，也可以不同步。同一实例在同一时刻可由不同输入计划得到不同目标。没有历史帧、未来发布时刻或真实阶段输入。Dataset 按需光栅化，未缓存每窗口热图。

## 审计与局限

- 参考 `RoboDojo/third_party/curobo/robot/x5_v2/robot_config.yml` 与 `Steer-S1/steer_s1/dataloader/robodojo_bbox.py`，投影沿 link6 局部 X 偏移 0.145 米，OpenGL 相机矩阵取逆再翻转 Y、Z。二维坐标为像素中心，缩放到 320×256 主区域。动作路径不加 TCP 偏移。
- 源子任务为闭区间，框是右下界不含的 xyxy。显式实例用 resolved_bbox，其余按活动子任务局部编号。place_target_bbox 不作为被操作对象。参考帧不晚于发布时间。原始条件仅存完整折线和引用，计划调度、逐帧进度和真实阶段分文件存放。
- 使用 facebook/sam2.1-hiera-tiny 的静态图像分割模块。Transformers 会提示原权重含视频模块，本流程仅加载单帧分割部分。关键帧间用双向 LK 多点、掩码传播和中位数位移，通过点数、前后向误差和框内约束筛选。object_tracks.npz 按 eN_ 前缀分轨，point_generation 变化表示重新播点，不可把两代的相同列当作同一点。object_masks/eN.npz 中 png 按 offsets 切分，长度为零代表未知。
- 运动检测参考 [RoboMaster](https://arxiv.org/html/2506.01943v3)。阈值以 25 Hz、640×480 主相机像素为基准，双阈值抑制亚像素噪声，3 帧连续证据约 120 ms，4 帧以上空洞不予跨越。小停顿保留在同一抓持内。真实接触缺失，关联为弱监督。发生长遮挡、手递手歧义、缺少可用掩码、独立身份不可确认、旋转或形变不可表达时，保留基础监督。几何和时序检查无法代替物理接触真值。
- `windows.parquet` 的 *_relations 是长度 32 的字节序列。0 当前计划，1 相容尾段，2 新意图，3 未知，255 原生填充。新意图按可辨识的下一份计划计算，缺失计划时统计未知。统计字段不能传入模型。原始未降级计划 ID 供审计使用，Base-replay 在 Dataset 中明确禁用两臂条件和 GPM。
- 没有加载 WAM、执行 VAE 或启动训练。权重路径和包版本见环境报告。
