"""Write the paired overnight research report from completed, on-disk measurements."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

from plot_idm_overnight import export


def read(path):
    return json.loads(path.read_text())


def display_list(items, digits=None):
    return "、".join("—" if x is None else (str(x) if digits is None else f"{x:.{digits}f}") for x in items)


def train_row(label,h):
    s=h["best_step"]
    v=next(v for v in h["validation"] if v["step"]==s)
    g=v["groups"]
    return (f"| {label} | {len(h['updates'])} | {s} | {v['score']:.4f} | {g['all']['mae'][2]:.4f} | "
            f"{g['open']['false_close_steps']}/{g['open']['open_steps']} | {g['closed']['gripper']:.4f} | "
            f"{g['designated_closing']['gripper']:.4f} | {h['peak_allocated_gib']:.2f} |")


def physical_row(label, s):
    ref="approach_cosine" not in s
    metrics=["—","—","基准"] if ref else [f"{s['approach_cosine']:.4f}",f"{s['approach_z_mae']:.4f}",
                                             "—" if s["mean_offset"] is None else f"{s['mean_offset']:+.1f}"]
    heights=s["peak_heights_cm"]
    n=s["n"]
    return ("| "+" | ".join([label,*metrics,display_list(s["physical_close_steps"]),
                 f"{s['grasp']}/{n}、{s['off_table']}/{n}",f"{min(heights):.2f}–{max(heights):.2f}",
                 f"{s['collision']}/{n}",f"{s['placed']}/{n}"])+" |")


def first_failure(label, rows):
    failed=[r for r in rows if not r["grasp"]]
    if not failed:
        missed=[r["demo"] for r in rows if not r["placed"]]
        return f"{label} 抓起全部四次。" + (f"演示 {display_list(missed)} 随后未成功放入后格，误差发生在抓起之后。" if missed else "四次均放入后格。")
    r=next((r for r in failed if r["early_empty_lock"] is not None),failed[0])
    close="没有出现物理收爪" if r["physical_close"] is None else f"第 {r['physical_close']} 步开始收爪"
    phase=(f"从第 {r['early_empty_lock']} 步起空爪闭合并持续到接近末端" if r["early_empty_lock"] is not None
           else "全程无双指同时接触书" if r["first_bilateral"] is None else f"第 {r['first_bilateral']} 步双指首次接触书")
    distance="" if r["at_close_distance_cm"] is None else f"当时两指中点距书体中心 {r['at_close_distance_cm']:.1f} cm。"
    return (f"{label}闭环中，演示 {r['demo']} {close}，配对专家为第 {r['expert_close']} 步。{distance}{phase}。"
            f"书体最高升高 {r['max_height_cm']:.2f} cm。四个初态中 {sum(x['first_finger_contact'] is not None for x in rows)}/4 "
            f"有指垫触书，{sum(x['first_bilateral'] is not None for x in rows)}/4 有同时双指接触。")


def phase_row(label, run, arm):
    with (run/"test/paired.csv").open() as records:
        rows=[r for r in csv.DictReader(records) if r["arm"]==arm]
    assert len(rows)==4
    phases=("pre_close","close","post_close")
    means=[np.mean([float(r[phase+"_"+axis+"_mae"]) for r in rows]) for axis in ("z","gripper") for phase in phases]
    return "| "+" | ".join([label, *(f"{x:.3f}" for x in means)])+" |"


def probe_row(name,run):
    motion=read(run/"test/probe-translation/summary.json")
    grip=read(run/"test/probe-gripper/summary.json")
    steps="、".join("/".join("开" if q is None else str(q) for q in pair) for pair in grip["predicted_first_close"])
    own=np.asarray(motion["own_direction_cosines"])
    direction=motion["arm_direction_cosines"]
    delta=[closed-opened for opened,closed in grip["gripper_means_after_transition"]]
    return (f"| {name} | {motion['directions_both']}/4 | {own.min():.3f} 至 {own.max():.3f} | "
            f"{min(direction):.3f} 至 {max(direction):.3f} | {grip['gripper_contrast']}/4 | {steps} | "
            f"{display_list(delta,5)} | {grip['max_matched_render_path_difference_mm']:.4f} |")


def make_report(base):
    v2,v3=base/"ft_v2",base/"ft_v3"
    hist=[read(run/"history.json") for run in (v2,v3)]
    decisions=[read(run/"test/decision.json") for run in (v2,v3)]
    assert all(h["status"]=="complete" for h in hist)
    assert decisions[0]["disposition"]=="B" and decisions[1]["disposition"]=="hard_stop"
    export(base,[v2,v3])
    reports=[read(run/"test/summary.json") for run in (v2,v3)]
    p=read(v3/"parent_training_coverage.json")
    schedule=read(v3/"schedule.json")["updates"][:len(hist[1]["updates"])]
    coverage=Counter(s["stratum"] for batch in schedule for s in batch)
    lora=read(v3/"lora_mask_check.json")
    def gates(d):
        a=[f"{stride} 步抓起 {sum(r['grasp'] for r in rows)}/4、接近阶段持续空闭 {sum(r['early_empty_lock'] is not None for r in rows)}/4"
           for stride,rows in d["physical"].items()]
        return "，".join(a+[f"平移跟随 {d['translation_following']}/4",f"夹爪跟随 {d['gripper_contrast']}/4"])
    summary2,summary3=(gates(d) for d in decisions)
    held=p["by_label_phase"]
    lines=["# 晨间科研报告｜非对称 Local IDM 的夹爪时序与真实抓书",
           "", "## 摘要", "",
           f"**执行了分支 B，实验已在 v3 配对复测后停止。** 在原四个隔离初态上，单训动作专家的 B2-FT-v2 为 {summary2}。"
           f"随后只训练一轮动作专家加视频 LoRA 的 B2-FT-v3，得到 {summary3}。"
           "本轮没有启动 RoboMaster 生成。"
           "[v2 分支判据](ft_v2/test/decision.json) · [v3 终止记录](ft_v3/test/decision.json)",
           "", "## 研究问题与实验设计", "",
           "屏蔽未来腕图的冻结 IDM 可以预测朝向书的运动，却在接近前持续收爪。上一轮仅更新 60 步，在原 10 个纯张爪 Val 窗口的 160 个控制步中误闭 155 次。"
           "同一训练窗口上，8 步过拟合使夹爪流匹配误差从 2.8411 降至至多 0.1359。本轮先检验提高预算和重采样转换窗口能否使动作专家学会区分张开、保持和闭合，"
           "再按真实抓起及视频跟随决定是否需要更新视频特征。[七维误差与原日志复算](ft_v2/report.md)",
           "", "两轮共用按原始演示及物理初态族隔离的三划分。Train 为 3,436 个 CF 片段和 442 条专家演示，Val 为 574 和 52，Test 隔离区为 86 和 6。"
           "闭环只计原书任务演示 0–3，演示 8、24 与演示 0 共享初态 43，全部隔离。CF 以 t、专家以 j+1 取首个动作标签。"
           "每个动作块输入当前双视角、8 维状态及未来外部视频，动作输出为 16×7。未来腕图键从第一层起屏蔽，训练没有任务文本和视频预测损失。"
           "[三划分](split.json) · [CF 回放](cf_branch_timing.json)",
           "", "两次正式训练均用 2 张 H20，微批量 1，每卡累计 5 个窗口。每次更新合计 6 CF、4 专家。"
           "优化器为 AdamW，峰值学习率 1e-5，线性 warmup 10 步后恒定，动量系数 0.9/0.95，权重衰减 0.1，梯度裁剪 2。"
           "仅凭 Val 选模。纯张爪及纯闭爪各自须有过半控制步预测符号正确，然后对 Z MAE / 冻结 Z MAE、纯张爪误闭率、纯闭爪 MAE / 2、跨闭爪 MAE / 2 等权平均。"
           "归一化的 2 为张开与闭合命令间的距离。每 50 步验证，最早 500 步判停。四次相邻验证若均未见任一关键指标实质改善才提前停止。"
           "v2 在第 400 步保存模型与 AdamW 状态后续训，前期所有 Val 读数均按用户指定的新选模规则重新计分。"
           "[过夜协议](overnight_decision.json) · [v2 配置](ft_v2/protocol.json) · [v3 配置](ft_v3/protocol.json)",
           "", "## 训练曲线与 Val 选模", "",
           "| 模型 | 实际更新 | 选中步 | 四项分数 ↓ | Z MAE，40 窗口 | 纯张爪误闭，160 步 | 纯闭爪 MAE，8 窗口 | 跨闭爪 MAE，20 窗口 | 首卡峰值分配 GiB |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
           train_row("B2-FT-v2",hist[0]),train_row("B2-FT-v3",hist[1]),"",
           "图中竖虚线为各自选中步。训练面板为 25 次更新的移动平均，Val 面板显示每次原始评估。"
           "冻结 B2 在同一 Val 面板上 Z MAE 为 0.09280，纯张爪误闭 153/160，纯闭爪 MAE 为 0.00391，跨闭爪 MAE 为 1.05254。"
           "[全时点 CSV](overnight_validation.csv) · [v2 训练记录](ft_v2/history.json) · [v3 训练记录](ft_v3/history.json)",
           "", "![两轮训练与验证曲线](overnight_validation.png)", ""]
    for name,h in zip(("v2","v3"),hist,strict=True):
        stop="达到预定步数上限" if h["stop_reason"]=="step_budget" else "连续四个验证间隔无实质改善后早停"
        steps=len(h["updates"])
        lines += [f"{name} {stop}，实际采样 {steps*6:,} 个 CF 与 {steps*4:,} 个专家窗口。累积训练计时 {h['elapsed_seconds']/60:.1f} 分钟，"
                  "包含验证和保存，初次加载和恢复作业的准备耗时另计。",""]
        first,last=h["updates"][:25],h["updates"][-25:]
        flow=[np.mean([x["flow_loss"] for x in block]) for block in (first,last)]
        grip_flow=[np.mean([x["flow_axis"][6] for x in block]) for block in (first,last)]
        lines += [f"前、后各 25 次更新的平均流匹配损失为 {flow[0]:.4f}、{flow[1]:.4f}，"
                  f"其中夹爪维的平均损失为 {grip_flow[0]:.4f}、{grip_flow[1]:.4f}。",""]
        milestones=[]
        for v in h["validation"]:
            if v["step"] in {0,300,500,1000,steps}:
                g=v["groups"]
                milestones.append(f"{v['step']} 步为 {g['all']['mae'][2]:.3f} / {g['open']['false_close_steps']}"
                                  f" / {g['closed']['gripper']:.3f} / {g['designated_closing']['gripper']:.3f}")
        lines += ["按 Z MAE、纯张爪 160 步中的误闭数、纯闭爪 MAE、跨闭爪 MAE 的次序，"
                  +"，".join(milestones)+"。",""]
    lines += ["## Test 闭环与独立探针", "",
              "每个初态按配对种子运行。在 20 Hz 真仿真中按所列步长重读双视角和本体状态，未来外部图像沿演示时钟取用。"
              "方向余弦和 Z 误差来自离线接近阶段，闭爪偏差为相对专家的有符号控制步数。物理收爪按实际指距记录。"
              "双指抓起使用 500 Hz 原生接触及连续至少 3 个控制步无桌面接触、升高至少 2 cm 的原判据，明显碰撞沿用 5 N。"
              "专家、A、冻结 B2 复用同初态、同种子、同协议的已有真实闭环。"
              "[参照原始逐例](ft60/test/paired.csv) · [v2 逐例](ft_v2/test/paired.csv) · [v3 逐例](ft_v3/test/paired.csv)","",
              "| 组别 | 方向余弦 | Z MAE | 平均闭爪偏差（步） | 物理收爪步，依演示 0–3 | 双指抓起 / 离桌 | 最高升高范围 cm | 明显碰撞 | 成功放入后格 |",
              "|---|---:|---:|---:|---|---|---:|---:|---:|"]
    for label,k in (("专家回放","expert"),("A，冻结双视角","A"),("B2，冻结遮蔽","B2")):
        lines.append(physical_row(label,reports[0][k]))
    for name,report in zip(("B2-FT-v2","B2-FT-v3"),reports,strict=True):
        for k,stride in (("B2-FT",16),("B2-FT-8",8)):
            if k in report:
                lines.append(physical_row(f"{name}，{stride} 步",report[k]))
    lines.append("")
    for name,d in zip(("v2","v3"),decisions,strict=True):
        lines.append(first_failure(name+" 16 步",d["physical"]["16"]))
        if d["need_eight"]:
            lines.append(first_failure(name+" 8 步",d["physical"]["8"]))
        else:
            lines.append("该轮 8 步重观测未触发。"+("16 步组仍有第 2 步及以前的物理收爪。" if d["any_step_two_closure"] else "16 步记录中没有符合条件的近距离抓空或碰撞。"))
        lines.append("")
    lines += ["四初态等权的离线误差按专家首闭步对齐。接近期截至首闭前第 5 步，转换期从首闭前 4 步至首闭后 4 步，随后统计 16 步。"
              "Z 为原 7 维动作中的垂直命令，夹爪命令两端相距 2。","",
              "| 组别 | 接近 Z | 转换 Z | 随后 Z | 接近夹爪 | 转换夹爪 | 随后夹爪 |",
              "|---|---:|---:|---:|---:|---:|---:|",phase_row("A",v2,"A"),phase_row("冻结 B2",v2,"B2")]
    for name,run,report in zip(("v2","v3"),(v2,v3),reports,strict=True):
        lines.append(phase_row(name+"，16 步",run,"B2-FT"))
        if "B2-FT-8" in report:
            lines.append(phase_row(name+"，8 步",run,"B2-FT-8"))
    lines.append("")
    lines += ["两项探针均固定当前双视角、本体和采样噪声。平移探针只反转 XYZ 命令，旋转和夹爪命令相同。夹爪探针从相同逐帧手臂、物体、相机姿态渲染，"
              "只替换真实闭爪分支的两指关节位置。一支全程张开，另一支自第 4 步起闭爪。表中“开”表示整块无持续闭爪指令。"
              "夹爪跟随要求张开支不闭、闭爪支出现持续闭爪且后段闭爪指令更大。分支 A 要求至少三对满足。"
              "[v2 平移](ft_v2/test/probe-translation/summary.json) · [v2 夹爪](ft_v2/test/probe-gripper/summary.json) · "
              "[v3 平移](ft_v3/test/probe-translation/summary.json) · [v3 夹爪](ft_v3/test/probe-gripper/summary.json)","",
              "| 模型 | 平移跟随 | 预测与各自物理方向的余弦 | 两支预测互相的余弦 | 夹爪跟随 | 张开支 / 闭爪支首闭步，依演示 0–3 | 闭爪支减张开支的平均夹爪指令，步 4–15 | 渲染最大 XYZ 差 mm |",
              "|---|---:|---:|---:|---:|---|---|---:|",probe_row("v2",v2),probe_row("v3",v3),"",
              "## 分支 B 的采样核查与视频更新","",
              f"v2 实际训练 {p['windows']:,} 个窗口，其中纯张爪 {held['open']:,}、跨转换 {held['closing']+held['release']:,}、纯闭爪 {held['closed']:,}，"
              "比例为 30% / 50% / 20%。v3 对 Train 三类近似等分，"
              f"实际抽到 {coverage['open']:,} / {coverage['closing']+coverage['release']:,} / {coverage['closed']:,}。"
              "纯闭爪指的是控制命令，并不保证已持物。"
              "[v2 实际覆盖](ft_v3/parent_training_coverage.json) · [v3 源数据核对](ft_v3/schedule_check.json)","",
              f"v3 从 v2 的 Val 选中权重初始化，对 30 个视频块的后 15 个块加入秩 8 的注意力投影 LoRA，与 {lora['action_params']:,} 个动作专家参数联合更新。"
              "开训前的逐参数反传发现，第 30 块的视频查询只产生视频输出，动作损失无法更新其两个低秩矩阵。"
              "正式训练使用第 16–29 块的查询和值投影，以及第 30 块的键和值投影。"
              f"可训练视频参数 {lora['adapter_params']:,}，Wan VAE 和视频原始权重冻结。在 Train 的非零适配器替换腕图检查中，"
              f"动作及全部参数梯度最大差分别为 {lora['comparison']['action_max']:.2g} 和 {lora['comparison']['max_abs']:.2g}。"
              "[适配器不变性检查](ft_v3/lora_mask_check.json)","",
              "## 解释、边界与建议","",
              f"v3 的离线接近方向余弦为 {reports[1]['B2-FT']['approach_cosine']:.4f}，v2 为 {reports[0]['B2-FT']['approach_cosine']:.4f}。"
              f"将训练窗口调为三类均衡并更新视频注意力后，四个 Test 初态中双指抓起由 {reports[0]['B2-FT']['grasp']}/4 变为 {reports[1]['B2-FT']['grasp']}/4。"
              "这轮联合干预无法分别估计重采样和 LoRA 对观测差异的贡献。","",
              "证据覆盖一个书任务、原四个配对初态与固定采样种子。Test 参与了按约定的分支决定，未参与参数更新或选择 checkpoint。"
              "反事实视频中的可见差异与成功动作跟随分别衡量输入和输出，端到端跟随失效本身不能证明视觉表征完全不含夹爪信息。",""]
    grip=read(v3/"test/probe-gripper/summary.json")
    rows3=decisions[1]["physical"]["16"]
    peak=max(rows3,key=lambda row:row["max_height_cm"])
    if not peak["grasp"]:
        lines += [f"v3 中书体升高最多的是演示 {peak['demo']}，最高 {peak['max_height_cm']:.2f} cm。"
                  +("该回合有明显碰撞。" if peak["collision"] else "")
                  +("500 Hz 追踪全程没有双指同时接触，未达到抓起判据。" if peak["first_bilateral"] is None
                    else "该回合出现双指接触，未达到持续离桌的抓起判据。"),""]
    lines += [f"夹爪探针的外部像素平均绝对差范围为 {min(grip['external_pixel_mae']):.4f}–{max(grip['external_pixel_mae']):.4f}（像素值范围 0–255）。"
              f"四对外部未来 latent 的最大绝对差分别为 {display_list(grip['external_latent_max_difference'],3)}，"
              f"当前 latent 与未来腕图 latent 的最大差分别为 {grip['current_latent_max_difference']:.3g} 和 {grip['masked_wrist_latent_max_difference']:.3g}。"
              "探针使用同一仿真积分时刻的原生指关节位置。训练集渲染核对显示，混用传感器时钟会在闭爪动作前引入像素差异。"
              "[渲染时钟核对](ft_v2/audit/render_geometry_aligned.log)",""]
    selected_val=f"val_{hist[0]['best_step']:04}.json"
    book_val=Counter(w["phase"] for w in read(v2/selected_val)["windows"] if w["task"]==9)
    drawn=read(v2/"schedule.json")["updates"][:len(hist[0]["updates"])]
    book_open=[w for update in drawn for w in update if w["task"]==9 and w["source"]=="real_demo" and w["stratum"]=="open"]
    lines += [f"固定 Val 面板中，抓书任务有 {sum(book_val.values())} 个窗口，其中纯张爪 {book_val['open']}、"
              f"跨闭爪 {book_val['closing']}、纯闭爪 {book_val['closed']}。"
              f"v2 的 Train 实际抽到了 {len(book_open)} 个抓书专家纯张爪窗口，其中 {sum(w['start']<=8 for w in book_open)} 个从原轨迹下标 0–8 开始。"
              "全任务 Val 的纯张爪误闭率因此不能直接回答抓书初始接近阶段能否保持张爪。"
              f"[Val 窗口逐项](ft_v2/{selected_val}) · [Train 实际抽样](ft_v2/schedule.json)",""]
    if decisions[1]["passed_all"]:
        lines.append("1. 先用独立留出初态验证 v3 的抓起与后格放置，保留本轮四个初态作为配对参照。")
        lines.append("2. 独立复测保持表现后，另立实验校准 RoboMaster 的时间尺度。")
    elif decisions[1]["gripper_contrast"]<3:
        lines.append("1. 在 Train / Val 的同姿态夹爪干预上比较 VAE 表征、视频块输出与动作读出，先定位夹爪差异在哪一段丢失。")
        lines.append("2. 从独立 Val 抓书父轨迹固定一批初始远距张爪窗口，并配对接触前闭爪窗口，分别回放验证两种时机，保留这四个 Test 初态作终局复测。")
    else:
        lines.append("1. 按首次双指接触对齐失败轨迹，比较专家与模型在接近高度、持握和放置阶段的实际偏差。")
        lines.append("2. 在额外独立初态上复核修正能否恢复抓起，再评估生成视频条件下的迁移。")
    target=base/"morning_report.md"
    temp=target.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(target)
    print(target)


if __name__=="__main__":
    make_report(Path(sys.argv[1]))
