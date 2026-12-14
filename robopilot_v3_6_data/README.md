# RoboPilot V3.6 短指令与执行状态监督

[当前推荐的复核版与标注标准](physical/reviewed/README.md) · [夹持版](physical/README.md)　下文介绍初版 V3.6。

本目录为独立的 V3.6 数据与加载代码。浏览 [检查页](reports/index.html)、[统计与局限](reports/final_data_report.md) 和 [各任务覆盖率](reports/coverage_by_task.csv)。本次没有切换线上作业。

## 浏览复核页面

单独下载 reports/index.html，用 Chrome 或 Edge 打开。页面内嵌全部展示图片、视频、封面及两份报告下载项，离线可用。若在服务器上直接浏览完整目录，可使用 reports/index_linked.html，保留同目录的 visualizations 和报告文件。运行 python review.py 会同时更新两个版本。

## 复现

在原有实验环境中执行以下命令。生成器只读访问旧版资产。已有完整任务分片会复用，想重做某个任务时将任务名附在 --all 后面。若修改通用规则，可显式传入全部任务名。

```bash
cd /ML-vePFS/novel_rd/jesse/experiments/robopilot-v3.3-data-engine/robopilot_v3_6_data
source env.sh
# 如果从空目录开始，先生成原有 V3.6 物理段和清洗前对照
mkdir -p state/pre_clean manifests annotations reports/visualizations
if [ ! -e state/pre_clean/windows.parquet ]; then
  python build.py --all
  cp manifests/{windows,segments,sampling_metadata}.parquet state/pre_clean/
fi
python mallet.py
python clean_objects.py
python build.py --all $(python -c "from build import jobs;print(' '.join(jobs()))")
python cleaning_report.py
python support_checks.py
python inspect_clean.py
python preview.py
python gallery.py
python visualize.py fold_clothes cover_blocks stack_bowls fill_pen_holder deposit_coin fasten_screws play_Xylophone
python report.py
python audit_states.py
python verify.py
python review.py
```

仅重跑叠衣并更新合并索引用 `python build.py --all fold_clothes`。在干净目录可以直接使用 `python build.py --all`。过程中的各任务临时分片位于 state。最终读取 manifests、annotations 和 clean，另需同工作区的 V3.3 至 V3.5 源文件。生成视频需要环境变量 FFMPEG 指向带 libx264 的 ffmpeg。

```python
from v36_dataset import DynamicDataset, collate
ds = DynamicDataset(split="train")
sample = ds[0]
batch = collate([ds[0], ds[1]])
```

V3.6 保留 V3.5 的原生字段、空间条件字段、变长批处理与 GPM 物理通道布局。独立加载入口为 v36_dataset.DynamicDataset。v36_sampling 暴露 TrainingRows 与 WindowSampler，可按既有采样配置使用。只测试过 CPU 读数、排列与张量打包。现有训练入口依然使用 V3.5。原有 Core 采样 25% 远高于当前自然占比，不能从兼容性验证推导出推荐训练比例。

## 如何读取一个窗口

- 原始 episode、split 与归一化文件复用 V3.5，按 episode_uid 和 t 对齐。保持真实 RGB、语言、动作与原生 Mask。读取入口为 v36_dataset.DynamicDataset。旧版采样程序不会自动切换。
- annotations/{episode_uid}.json 是清洗前的物理段。clean/{episode_uid}.json 和同名 npz 按示范覆盖改动，manifests/segments.parquet 为合并后的段。保留已有段文件，重建发布时间、失效时刻和有效窗口。若要修改几何切分，先将对应的旧段 JSON 移到备份目录再重建。state/previous 仅保留上次逐窗发令索引供比较，不参与加载。
- manifests/windows.parquet 中每臂 plan_id 指向 Episode 内首段，0 表示该臂无条件。segments 为 0、1 或 2。有第二段时由首段的 next_id 找到同一交互的物体。issue 是发令帧，until 是首个不再发布的帧，goal 是最后一段的物理结束边界。时间信息只在数据侧使用。
- 以发令帧为起点，按序抽稀完整密集曲线。整条指令共享曲线和发令时已有的参考 Mask。可配对的接近与物体运动共用一条指令。无法在发令时合法取得物体引用时不提前配对。参考轮廓记录最初位置，不表示当前观测中的物体位置。
- 固定运动条件只含 entity_plans、entity_paths、point_present、entity_types、entity_present、plan_present、reference_entities、reference_present、reference_ids。每臂至多两个槽，类型 0、1、2 分别表示缺省、EEF 和 OBJECT。entity_plans 形状为 [2,K,48,40]。不添加历史图像、真实阶段或进度输入。
- future_gpm_target 与 future_gpm_valid 为 [2,2,K+1,48,40]，依次为锚点、手臂、路径与活动实体、空间。腕部区域不监督。沿用现有 Layout 打包到 [44,2,24,20]。动态栅格化，不存逐窗 Heatmap。
- 未来在段开始前保留完整路径，执行中按密集弧长与有序折线的对应关系截取后缀。最后连续处于终点 2 像素内的有效轨迹监督为终点高斯，配对路径的第一槽也保持已到达的位置。最后一段的物理终点帧仍可监督。其后如指令已失效，屏蔽旧路径，不切换新意图。活动实体始终查询原指令，物体阶段开始后只用该实例当时的真实 Mask，找不到就屏蔽。EEF 用实测 TCP。目标点不证明真实接触或任务成功。
- sampling_metadata.parquet 保留候选 ID、原因、角色、每臂风险、自然回位与新意图比例，均用于审计。未知运动超过一半、新意图超过 25%、未提供的关键事件或低置信度会在对应手臂上触发风险。若另一臂仍有可用引导，窗口归入 Transition，保留整段语言和双臂动作。两臂都没有可用引导时，有候选归 Conflict，无候选归 NoGuidance。completed 字段仅表示到达物理结束边界，统计真实标签状态请使用 reports/anchor_states.csv。

## 物体清洗

新增段保存在 clean，优先于原 annotations。首次复现必须先生成未清洗版本。仅重做木琴时依次执行 python mallet.py、python clean_objects.py play_Xylophone、python build.py --all play_Xylophone，然后刷新报告和可视化。轨迹审核使用 inspect_clean.py，黄色是当帧观测，白点是代表点。与训练条件图的发令时轮廓分开阅读。原始数据、分割和训练检查点均不在 Git 中。

## 夹持点引导实验

[物理抓持版](physical/README.md) 使用独立索引和 PhysicalDataset。未替换默认版本。对比视频与新增点的近景见 [离线复核页面](physical/reports/index.html)。
