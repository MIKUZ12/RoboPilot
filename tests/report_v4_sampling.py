"""Build the Option A report from completed, measured artifacts. Usage: python script RUN."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def numbers(values, digits=None):
    return "、".join("—" if v is None else str(v) if digits is None else f"{v:.{digits}f}" for v in values)


def table(lines, headings, rows):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value,bool):
            return "是" if value else "否"
        return str(value)
    lines.append("| "+" | ".join(headings)+" |")
    lines.append("|"+"|".join("---" for _ in headings)+"|")
    lines.extend("| "+" | ".join(map(cell,r))+" |" for r in rows)
    lines.append("")


def exposure_rows(ledger, best, last_val, logged, budget):
    rows=[]
    for label,step in (("选中权重",best),("最后一次验证",last_val),
                       ("已记录的训练前缀",logged),("全预算计划",budget)):
        replacements=[r for r in ledger if r["update"]<=step]
        conflict=[r for r in replacements if r["reason"]=="parent_open_cf_close"]
        rows.append([label,step,step*10,step*6,len(replacements),len(conflict),
                     sum(r["original_six_arm_axes_equal"] for r in conflict)])
    return rows


def report(run):
    history=read(run/"history.json")
    decision=read(run/"test/decision.json")
    assert history["status"]=="complete" and decision["disposition"]=="hard_stop"
    assert decision["c_recommendation"]==("Go" if decision["passed_all"] else "No-Go")
    best=history["best_step"]
    assert 0<best<=len(history["updates"])<=1200
    val=next(x for x in history["validation"] if x["step"]==best)
    passing=val["eligible"]
    assert passing==(history["selection_status"]=="passed_all_v4_validation_guards")
    test=read(run/"test/summary.json")
    old=read(run.parent/"ft_v2/test/summary.json")
    motion=read(run/"test/probe-translation/summary.json")
    grip=read(run/"test/probe-gripper/summary.json")
    assert motion["directions_both"]==decision["translation_following"]
    assert grip["gripper_contrast"]==decision["gripper_contrast"]
    strides=["16","8"] if decision["need_eight"] else ["16"]
    assert sorted(decision["physical"])==sorted(strides)
    cases=[(s,r) for s in strides for r in decision["physical"][s]]
    for stride in strides:
        assert sorted(r["demo"] for s,r in cases if s==stride)==list(range(4))
    cross=[read(run/"cross"/f"task_{t}.json") for t in (5,7)]
    for r,(task,ep) in zip(cross,((5,11),(7,14)),strict=True):
        assert (r["task"],r["episode"])==(task,ep) and Path(r["checkpoint"]).name==history["best_checkpoint"]
        assert r["executed"]>=32 and len(r["first_two_chunks"])==2
    lines=["# Option A｜起始段误闭与抓书闭环","",
           f"**{decision['c_recommendation']}。** 在冻结 B2 上重训动作专家，Val 选中第 {best} 步。"
           +("该候选通过全部预设 Val 条件。" if passing else "没有训练候选通过全部 Val 条件，本次使用预设的诊断回退权重复测。")
           +f"四个 Test 初态上，16 步模式双指抓起 {test['B2-FT']['grasp']}/4，平移反事实跟随 {motion['directions_both']}/4。"
           +"本轮止于约定复测，未执行 RoboMaster C 组。","",
           "## 起始位置的变化","",
           "在锁定 Val 演示 14、22、43 上，以 v2 第 1,100 步逐帧扫描 t=0…20。以下“持续全开起点”表示从该 t 起至 t=20 的每个窗口均正确预测全部 16 个张爪命令。",""]
    cliff=read(run/"cliff/summary.json")
    grid=[]; phases=[]
    for ep,v in sorted(cliff["episodes"].items(), key=lambda kv:int(kv[0])):
        grid.append([ep,numbers(v["grid_closed"]),v["first_all_open"],v["stable_all_open_through_20"],numbers(v["mixed"]) or "无"])
        for label,key in (("边界前","before"),("边界后含边界","at_or_after")):
            if key in v["phase"]:
                data=v["phase"][key]
                phases.append([ep,label,data["n"],*[f"{a:.3f}" for a in data["mean"]]])
    table(lines,["演示","误闭步数 / 16，依 t="+numbers(cliff["grid"]),"首次全开","持续全开起点","块内开闭混合的 t"],grid)
    if phases:
        table(lines,["演示","时段","窗口数","专家路径长 cm","专家净位移 cm","当前 Z cm","左指 qpos mm","右指 qpos mm"],phases)
    lines+=["状态为当前观测，路径和净位移为随后 16 个控制步。相邻窗口重叠，这些量的共同变化不能单独定位起因。[逐帧扫描](cliff/summary.json)","",
            "## 对照、样本暴露与选模",""]
    exposure=read(run/"initial_exposure.json")
    intervention=read(run/"sampling_intervention.json")
    ledger=read(run/"replacement_ledger.json")["replacements"]
    assert len(ledger)==intervention["total_slots"]-intervention["unchanged_slots"]
    logged=history["updates"][-1]["step"]
    last_val=history["validation"][-1]["step"]
    budget=intervention["total_slots"]//10
    assert best<=last_val<=logged==len(history["updates"])<=budget
    stopped=run/"user_stop.json"
    ending=""
    if stopped.exists():
        record=read(stopped)
        assert (record["selected_step"],record["last_validated_step"],record["last_logged_update"])==(best,last_val,logged)
        ending=(f"按用户指示提前停训。日志最后记录第 {logged:,} 步，最后一次验证在第 {last_val:,} 步，"
                f"可恢复的优化器快照在第 {record['optimizer_snapshot_step']:,} 步。中止发生在两次写日志之间，未记录的尾部更新数未知。"
                "[提前停止记录](user_stop.json)")
    rows=[]
    for source,label in (("real_demo","专家"),("counterfactual_dynamics","CF")):
        s=exposure["v2_full"][source+"/parent"]
        rows.append([label,f"{s['early']}/{s['windows']}",f"{s['early_with_close']}/{s['early']}",
                     f"{s['early_eligible_open']}/{s['eligible_open']}",f"{100*exposure['natural_pure_open_rates'][source]:.2f}%"])
    table(lines,["v2 原 15,000 窗","轨迹 t=0…15 / 总窗","其中含闭爪 / 早期窗","早期纯张爪 / 采样纯张爪","自然合规纯张爪中的早期占比"],rows)
    lines += [f"按来源匹配，早期纯张爪占比为 {100*exposure['pooled_source_matched_observed']:.2f}%，自然合法起点对应 {100*exposure['pooled_source_matched_natural']:.2f}%。"
              +("启用了起始覆盖保底。" if exposure["floor_enabled"] else "按锁定规则未启用起始覆盖保底。")
              +f"全预算计划中，保持原位的 CF 有 {intervention['untouched_cf_without_16_parent_labels']} 窗缺少完整父标签，其干预类别无法确认。"
              +"同下标的 CF 局部起点可能位于父轨迹中后段。这里的 CF 早期取父物理时钟。[抽样账本](initial_exposure.json) · [替换清单](replacement_ledger.json)",""]
    table(lines,["统计前缀","截至更新","总窗口","CF 窗口","全部替换","父开 CF 含闭","其中六轴臂控相同"],
          exposure_rows(ledger,best,last_val,logged,budget))
    chosen=[r for r in ledger if r["update"]<=best]
    observed=[r for r in ledger if r["update"]<=logged]
    chosen_books=sum(r["original"]["task"]==9 for r in chosen)
    chosen_early=sum(0<=r["original_parent_start"]<=15 for r in chosen)
    book_starts=[r["original_parent_start"] for r in observed if r["original"]["task"]==9]
    lines += ["表中窗口数按训练抽样计数，包含同一窗口的重复暴露。选中权重只经历了自己所在行的训练前缀。"+ending,"",
              f"按被替换窗口的任务与原始父轨迹时钟复核，第 {best} 步前缀的 {len(chosen)} 次替换中，抓书为 {chosen_books} 次，"
              f"全任务起始段 t=0…15 也只有 {chosen_early} 次。到最后记录的第 {logged:,} 步，{len(observed)} 次替换中抓书占 {len(book_starts)} 次，"
              f"这些窗口的父起点为 {numbers(book_starts) or '无'}，其中 {sum(0<=t<=15 for t in book_starts)} 次落在 t=0…15。"
              "直接针对抓书起始段的采样干预很弱，行为差异也可能来自其他任务或阶段的训练样本。","",
              f"两张 H20、有效 batch 10、每次 6 CF 配 4 专家、仅动作流损失，学习率 1e-5，10 步 warmup。"
              +f"记录训练计时 {history['elapsed_seconds']/60:.1f} 分钟，首卡峰值分配 {history['peak_allocated_gib']:.2f} GiB。"
              +"前 500 步每 50 步验证并保存权重，每 100 步保存优化器。续训计划的验证及保存点为 600、800、1,000、1,200 步，实际观测时点见下表。"
              +"原 40 窗之外，3 个抓书远距、3 个接触前、其他 9 个任务各一个张爪起点。抓书 demo 14 同时计入十任务起点。[选模协议与评估频率](validation_protocol.json)",""]
    rows=[]
    for v in history["validation"]:
        g=v["groups"];o=v["opening"]
        rows.append([str(v["step"])+(" ★" if v["step"]==best else ""),f"{g['all']['mae'][2]:.4f}",
                     f"{g['open']['false_close_steps']}/160",f"{g['closed']['gripper']:.4f}",f"{g['designated_closing']['gripper']:.4f}",
                     f"{o['book']['first_errors']}/3",f"{o['multitask']['first_errors']}/10",numbers(o["contact_offsets"]),
                     "通过" if v["eligible"] else "未通过"])
    table(lines,["Val 更新","Z MAE","纯开误闭","纯闭 MAE","跨闭 MAE","书首步误闭","多任务首步误闭","接触前首闭偏差（步）","全部条件"],rows)
    failed=[k for k,v in val["selection_guards"].items() if not v]
    if failed:
        lines += ["所选诊断候选未过的检查为 "+"、".join(failed)+"。[原始 Val 记录](history.json)",""]
    controls=[]
    for path in sorted(run.glob("v2_control_*.json")):
        baseline=read(path)
        book=[r for r in baseline["rows"] if r["cohort"]=="val_far"]
        multi=[r for r in baseline["rows"] if r["task_start"]]
        contact=[r for r in baseline["rows"] if r["cohort"]=="val_cross"]
        controls.append([f"v2 第 {baseline['step']} 步",f"{sum(r['first_false'] for r in book)}/3",f"{sum(r['first_false'] for r in multi)}/10",numbers(r["predicted_close"] for r in contact)])
    controls.append([f"v4 第 {best} 步",f"{val['opening']['book']['first_errors']}/3",f"{val['opening']['multitask']['first_errors']}/10",numbers(val["opening"]["contact_pred_onsets"])])
    table(lines,["扩展 Val 对照","抓书起始误闭","十任务起始误闭","接触前块首闭步（真值 8、8、11）"],controls)
    lines+=["## 真实仿真及反事实结果","",
            "按原四个隔离抓书初态统计，方向余弦、Z 动作 MAE 与首闭指令偏差来自离线配对。物理收爪、碰撞及后格放置取自 20 Hz 闭环，双指抓起用 500 Hz 接触核对。专家、A、B2 及 v2 为已有同协议实测。",""]
    groups=[("专家",test["expert"]),("双视角 A",test["A"]),("冻结 B2",test["B2"]),("v2",old["B2-FT"]),("v4，16 步",test["B2-FT"])]
    if decision["need_eight"]: groups.append(("v4，8 步",test["B2-FT-8"]))
    rows=[]
    for label,s in groups:
        rows.append([label,*[f"{s[k]:.4f}" if s.get(k) is not None else "—" for k in ("approach_cosine","approach_z_mae")],
                     numbers(s.get("close_offsets",[])) or "基准",numbers(s["physical_close_steps"]),
                     f"{s['grasp']}/4",numbers(s["peak_heights_cm"],2),f"{s['collision']}/4",f"{s['placed']}/4"])
    table(lines,["模型","方向余弦","Z MAE","指令偏差（demo 0–3）","物理收爪步","双指抓起","最高升高 cm（demo 0–3）","碰撞","放后格"],rows)
    table(lines,["v4 步长","demo","首块第0步持续闭爪","过早空闭持续至接近末端","首块已空闭","双指首次触书","抓起","放置"],
          [[s,r["demo"],r["sustained_command_at_zero"],r["early_empty_lock"],r["initial_empty_lock"],r["first_bilateral"],r["grasp"],r["placed"]] for s,r in cases])
    lines+=["8 步重观测"+("已按近端失误条件执行。" if decision["need_eight"] else "未满足触发条件。")
            +f"16 步组在前两步已物理收爪={decision['any_step_two_closure']}，符合近端失误定义={decision['near_miss_or_collision']}。[逐例闭环](test/paired.csv) · [决策记录](test/decision.json)","",
            f"同初态反向平移跟随 **{motion['directions_both']}/4**。保持全部手臂轨迹不变，仅改变外部手指开合，"
            +f"夹爪跟随 **{grip['gripper_contrast']}/4**，该现象不参与 C 组门槛。"
            +"[平移探针](test/probe-translation/summary.json) · [夹爪探针](test/probe-gripper/summary.json)",""]
    table(lines,["跨任务 Val 复测","demo","首块误闭 / 16","次块误闭 / 16","模型 / 专家首闭指令步","物理首次收爪步","实际执行步数"],
          [[r["task"],r["episode"],f"{r['first_two_chunks'][0]['false_close_steps']}/16",f"{r['first_two_chunks'][1]['false_close_steps']}/16",
            numbers([r["model_first_command"],r["expert_first_command"]]),r["first_physical_close"],r["executed"]] for r in cross])
    lines+=["## 判断边界","",
            "判据要求任一实测步长同时达到至少 3/4 双指抓起且没有提前空闭，再加平移跟随 4/4。测得结果支持 **"+decision["c_recommendation"]+"**。"
            +"本结论覆盖四个抓书初态、一个固定推理种子。任务 5 demo 11 与原 40 窗中的 CF 样本共享父轨迹，其跨任务数据属于 Val 个案。"
            +"扩展选模仍在同一书任务 Val 保守族内。筛去的 CF 是有来源记录的反事实动作，采样条件本身不能证明每个被替换的窗口都存在真实无接触。"
            +"训练和约定的复测均已结束。"]
    dest=run/"report.md"
    temp=dest.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(dest)
    print(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    report(parser.parse_args().run)
