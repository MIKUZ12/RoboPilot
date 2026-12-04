"""Summarize paired inference with matched camera, state, trajectories, and noise."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/"experiments/idm-asymmetric-r1/zero_diagnosis/trace"
def read(path):
    return json.loads(path.read_text())
def summaries(path):
    return {r["name"]:r for r in read(path)}
def trajectory(path):
    return np.asarray([r["denoise_gripper"] for r in read(path)])

def main():
    metrics=[summaries(ROOT/f"{v}_summary.json") for v in ("v2","v3")]
    traj=[trajectory(ROOT/f"{v}_demos.json") for v in ("v2","v3")]
    layers=[("rgb_global","全图 RGB，0–255"),("rgb_finger_roi","手指干预局部 RGB，0–255"),
            ("latent","Wan 每视角 8×8 latent"),("video_L00","视频块输入，每视角 4×4 token")]
    layers.extend((f"video_L{i:02}",f"视频块 {i} 输出") for i in (1,7,14,16,22,29,30))
    layers.extend([("video_key_L30","视频块 30 的 K"),("video_value_L30","视频块 30 的 V"),
                   ("action_L14_noise00","动作块 14，去噪起点"),
                   ("action_L30_noise00","动作块 30，去噪起点"),
                   ("head_in_00","动作头前共享隐藏态，去噪起点"),
                   ("grip_axis_hidden_00","隐藏态在夹爪输出权重单位方向的投影，去噪起点"),
                   ("head_flow_grip_00","夹爪流，去噪起点"),
                   ("head_in_19","动作头前共享隐藏态，最后一次去噪"),
                   ("head_flow_grip_19","夹爪流，最后一次去噪"),
                   ("gripper_command","最终 16 个夹爪指令")])
    lines=["# 同轨迹夹爪干预的逐层追踪","",
           "四对既有抓书探针中，每对当前双视角、本体和未来相机、手臂、物体姿态完全相同。闭爪支从第 4 个控制步起改变手指关节。两模型沿用种子 173 和原 20 次去噪。16 个完整动作块与对应存档的最大差均为 0。","",
           "对每一级，以始终张开支为基准，将四例、全部相关时空位置与通道拼合，报告最大绝对差、平均绝对差和差向量二范数除以基准二范数。各级量纲与基准幅度不同。局部 RGB 为每例两支变化像素的时空支持包围框外扩四像素，全图与局部均统计 16 帧。只有 0.334%–0.348% 的时空像素变化。","",
           "实测双视角 Wan 张量为 [1,48,5,8,16]。每视角 8×8 格点经 2×2 patch 嵌入后形成 4×4 token。视频块在第一次去噪时使用稠密可见性和实际 KV 缓存识别动作查询可读的 4 帧 × 16 个未来外部位置。末层的视频 K/V 直接供该层动作查询读取。动作头前的 2048 维共享隐藏态投影到 7 维输出，夹爪对应线性头权重的第 7 行。原始 RGB、残差空间、流和最终指令的相对百分比只衡量此项干预的幅度。","",
           "| 位置 | v2 最大绝对差 | v2 平均绝对差 | v2 相对 L2 | v3 最大绝对差 | v3 平均绝对差 | v3 相对 L2 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for key,label in layers:
        row=[label]
        for m in metrics:
            a=m[key]
            row += [f"{a['max_abs']:.6g}",f"{a['mean_abs']:.6g}",f"{100*a['relative_l2']:.4f}%"]
        lines.append("| "+" | ".join(row)+" |")
    lines+=["","## 第 0 个控制步的去噪轨迹","","各列为同一采样时刻在四个初态上的平均值。零次为随机初值，第 20 次为输出。第 0 个控制步两支的真值都是张开，只有第 4 步起目标才分歧。","",
            "| 已完成去噪次数 | v2 张开支 | v2 闭爪支 | v3 张开支 | v3 闭爪支 |","|---:|---:|---:|---:|---:|"]
    for i in (0,1,5,10,15,19,20):
        values=[f"{v:.5f}" for s in traj for v in s[:,:,i,0].mean(axis=0)]
        lines.append("| "+" | ".join([str(i),*values])+" |")
    lines+=["","两版的外部视频块在前半段、中段和末段均保留百分级差异。首次去噪时，v3 动作块 14 与块 30 的相对响应分别为 5.60% 和 0.80%，投影前归一化与调制后为 1.96%。v3 的首、末夹爪流响应分别为 1.65% 和 1.44%，最终指令降至 0.067%。归一化分母随层而变。单凭范数不能确定夹爪语义的可解码程度，也不能把最终抑制归给某一个算子。",""]
    neg=ROOT/"v3_negative_seed.json"
    if neg.exists():
        data=read(neg);ss=np.array([r["denoise_gripper"] for r in data["demos"]])
        first_pos=np.argmax(ss[:,:,:,0]>0,axis=2)
        lines+=[f"## 辅助负初噪对照","","自 174 起按种子顺序，只检查首步初噪，在得到首个负值前不读取动作预测。"
               f"选中种子 {data['seed']}，其初值为 {ss[0,0,0,0]:.5f}。"
               f"四对的最终第 0 步平均指令为张开支 {ss[:,0,20,0].mean():+.4f}、闭爪支 {ss[:,1,20,0].mean():+.4f}，"
               f"其中分别有 {sum(ss[:,0,20,0]>0)}/4 和 {sum(ss[:,1,20,0]>0)}/4 发出闭爪指令。四对中的两个分支均在第 {first_pos.min()}–{first_pos.max()} 次去噪后由负转正。"
               "这项对照只检验一个额外种子。[负初噪逐步记录](v3_negative_seed.json)",""]
    check=ROOT/"coupling_check.json"
    if check.exists():
        c=read(check)
        lines+=["## 冻结视频块与动作分支的耦合核查","",
                "固定演示 0 的张开支、同一 latent 和采样种子，对 v2 和 v3 的首层做直接比较。"
                f"全部 {c['num_video_queries']} 个可读未来外部 query 的位置相同，每个均可读取 {int(c['action_keys_per_query'][0])} 个动作键。"
                "视频 query 输入和视频 K/V 在两个模型间最大差均为 0，"
                f"动作 K/V 的跨模型相对差分别为 {100*c['action_key']['relative_l2']:.2f}% 和 {100*c['action_value']['relative_l2']:.2f}%。"
                f"首层联合注意力后的外部视频隐藏态跨模型相对差为 {100*c['video_output']['relative_l2']:.3f}%。"
                "冻结早期视频投影仍允许动作分支经联合注意力改变视频隐藏态。[首层耦合实测](coupling_check.json)",""]
    control=ROOT/"translation/v3_summary.json"
    if control.exists():
        t=summaries(control);g=metrics[1]
        lines+=["## 平移阳性对照","","对既有四对仅反转 XYZ 的 v3 探针，使用与夹爪干预完全相同的提取路径。下表为百分数，平移视频与手指干预在图像变化面积和物理内容上不同。","",
                "| 位置 | 夹爪干预相对 L2 | 平移干预相对 L2 |","|---|---:|---:|"]
        for k,label in (("rgb_global","全图 RGB"),("latent","Wan latent"),("video_L14","视频 L14"),("video_L30","视频 L30"),
                        ("head_in_00","动作头前，去噪起点"),("actions","最终 7 维动作"),("gripper_command","最终夹爪")):
            lines.append(f"| {label} | {100*g[k]['relative_l2']:.4f}% | {100*t[k]['relative_l2']:.4f}% |")
        lines+=["","[平移阳性对照](translation/v3_summary.json)",""]
    lines+=["[v2 逐层逐初态明细](v2_activations.csv) · [v3 逐层逐初态明细](v3_activations.csv) · [v2 去噪轨迹](v2_demos.json) · [v3 去噪轨迹](v3_demos.json)"]
    (ROOT/"trace_report.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
