from entities import *

def main():
    s=load(REPORT/'summary.json');c=s['counts'];n=c['total']
    per=pd.read_csv(REPORT/'coverage_by_task.csv')
    tests=load(REPORT/'loader_checks.json')['checks']
    pilot=load(REPORT/'pilot_checks.json')['checks']
    fmt=lambda k:f'{c[k]:,}（{100*c[k]/n:.2f}%）'
    doc=f"""# RoboPilot V3.5 实体运动序列重构报告

35 项任务，3,500 条演示，{n:,} 个原生窗口。按 episode_uid 和 t 逐行比对 V3.4，无重复和遗漏。原始同步 HDF5、V3.3 和 V3.4 只读复用，未启动训练。

## 覆盖率如何理解

- 至少一臂有静态条件的窗口从 {fmt('v34_assigned')} 增至 **{fmt('assigned')}**。3,498 条演示有条件。传送带 75 和 79 两条演示因投影无效或末段未完成，没有获得可靠计划。
- Core 与 Transition 合计 {fmt('regular')}，V3.4 为 {fmt('v34_regular')}。这两个版本有不同的运动段和风险判据，差异包含分类变化。Core 从原来的 414,484 下降到 {fmt('core')}，Transition 为 {fmt('transition')}。新增段与多物体合并保守地标记为边界不确定。
- Conflict 为 {fmt('conflict')}，NoGuidance 为 {fmt('no_guidance')}。Conflict 中的引导照常返回，适合单独分层评估。全部窗口保留真实视频与动作。上述比例是离线标注和分类覆盖率，没有测量策略性能。
- 至少一个未来锚点有任一有效监督的窗口 {fmt('any_gpm')}，两锚点均有监督 {fmt('two_anchors')}，至少一个锚点存在未完成且有效的路径 {fmt('any_remaining')}。后者在 Core 与 Transition 内有 {fmt('regular_remaining')}。有效的完成态允许零路径。
- V3.4 的 355,680 个 C/C 中恢复 {c['old_none_recovered']:,} 个窗口，{c['old_none_regular']:,} 个进入 Core 或 Transition。原有计划的 443,555 个 Replay 中 {c['prior_replay_plan_regular']:,} 个转入这两类。原 Core 与 Transition 中 {c['prior_regular_conflict']:,} 个转为 Conflict，没有直接关闭其引导。详见 migration.csv。

## 序列与几何

{s['plans']:,} 条单臂计划中包含 {s['segments']:,} 个运动段，包括 {s['segment_types']['EEF']:,} 个 EEF 和 {s['segment_types']['OBJECT']:,} 个 OBJECT。每臂独立发布。观察到的长度范围为 1 至 {max(map(int,s['plan_length']))} 段，不设固定三段上限。多段计划涉及 {fmt('ordered_multi_segment')} 个窗口，未来 32 步内已发布计划内部存在切换的有 {fmt('internal_switch')}。含物体段的窗口 {fmt('object_plan')}，仅有 EEF 段的窗口 {fmt('eef_only')}。同臂双物体计划 {s['multi_plans']} 条，覆盖 {s['multi_tasks']} 个任务的 {s['multi_episodes']} 条演示和 {c['multi_object']:,} 个窗口，其中 {c['multi_object_regular']:,} 个在 Core 或 Transition。

在旧物体或 EEF 计划未覆盖的区间，用夹爪开闭和连续 5 步低于或等于 1 mm 的停顿划分 TCP 运动。要求至少 4 帧，离起点最大三维位移至少 1 cm、二维位移至少 8 个 Canvas 像素，全部投影可用且无单步 8 cm 以上跳变。录像结束时仍在移动的新增末段不强行补齐。以上只约束新提取段。原有短促按压、敲击和真实单点撤离端点继续保留。连接运动以实测几何和事件为界，不按窗口长度切。共保留 1,713 个连接段。不会为只有低位移的旋转构造虚假二维物体轨迹。轨迹按有序实测弧长映射，完整条件不附带速度、时长或真实进度。

## 防止参考帧泄漏

默认在参考不足时分开发计划。对 858 条演示的 1,456 个连续候选，仅用第二个物体在已规划路径中的起点，在发布时的真实头视角画固定 64 像素提示框，送入本地 SAM2.1 tiny。没有把未来框或掩码复制到输入。真实后续观测仅作离线核验。要求分割得分至少 0.80，起点落在掩码内，和后续合法原掩码重叠 IoU 至少 0.80，内区不少于 20 像素，TCP 距离至少 10 像素。每四帧及末帧复核内区像素颜色变化，至少 85% 的像素平均通道差小于 18。假设此时目标可见且尚未移动。因此遮挡、活动目标或早期观测不足时不合并。长物体边缘可能受固定提示框裁剪，身份一致性为规则判定，未人工逐帧确认。

277 个候选通过检查。两处相邻配对复用中间计划，采用最早合法配对，最终合并 275 对。只有后一物体的所需参考在初次发布时已具备才合并，未将第三个物体自动追加。核查了 {s['checks']['checked_references']:,} 个带参考段的引用时点和掩码非空性。验证了所有 {s['checks']['verified_shared_effects']} 个双臂共享效果，逐个在共同区间中点检查物体剩余图与活动实体有效性。双臂参与同一物体的起止时间可不同。

## 窗口抽检和局限

代表性阶段抽取覆盖 35 个任务的 38 条演示，真实原生读取 {pilot['native']} 次。最终清单中抽检 {tests['native']} 次，包含 {tests['next_plan_excluded']} 个跨到下一计划的单臂锚点、{tests['occluded']} 个物体不可见锚点及 {tests['padded']} 个越界补齐锚点。比较原生图像、提示、动作、状态与掩码，测试变长批次、起点至当前窗口的静态条件、完整待执行段、完成清零、遮挡和 Pixel shuffle 往返。全量窗口比对范围是索引，没有解码每个训练窗口。人工查看了真实序列叠图和 12 个任务的代表性早期掩码。操作意图交由未来模型学习，无显式夹爪事件输入，无法由这些检查推断抓取成功率。

模型侧的通道折叠、计划发布策略和采样权重仍待实验。数据侧保留每段独立图和有序几何点，使用批内动态补齐。训练目标锚点暂定 t+16 和 t+32，保留逐帧进度。详细接口和复现命令见 README.md。

## 逐任务覆盖

|任务|全部|V3.4 有计划|V3.5 有计划|计划覆盖|Core|Transition|Conflict|无计划|Core + Transition 占比|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for r in per.itertuples():
        doc+=f'|{r.task_name}|{r.total:,}|{r.v34_assigned:,}|{r.assigned:,}|{r.assigned_pct:.2f}%|{r.core:,}|{r.transition:,}|{r.conflict:,}|{r.no_guidance:,}|{r.regular_pct:.2f}%|\n'
    (REPORT/'final_report.md').write_text(doc)
if __name__=='__main__':main()
