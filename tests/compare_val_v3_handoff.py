"""Pair observed v3 EEF drift and physical outcomes with the saved v2 and expert runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from diagnose_val_drift_positions import EPISODES, START, nearest_on_path
from idm_book_data import ROOT, write_json
from measure_val_grasp_holds import measured


BASE = ROOT / "experiments/idm-asymmetric-r1"
V2 = BASE / "val_spatial_drift_v2"
OUT = BASE / "val_v3_handoff"


def read(path):
    return json.loads(path.read_text())


def spatial(eef, expert, close_obs, camera):
    assert np.max(np.abs(eef[:START+1] - expert[:START+1])) < 1e-4  # cm
    delta = eef[:close_obs+1] - expert[:close_obs+1]
    xyz = delta[START+1:]
    dep = xyz @ camera
    net = delta[-1] - delta[START]
    window = {}
    for obs in (15, 30, 45, close_obs):
        vector = delta[obs]
        window[str(obs)] = dict(dx=float(vector[0]), dy=float(vector[1]), dz=float(vector[2]),
                                xy=float(np.linalg.norm(vector[:2])), depth=float(vector @ camera))
    near = nearest_on_path(eef[close_obs], expert, close_obs - 15, close_obs + 15)
    near["offset_control_steps"] = near["reference_obs"] - close_obs
    return dict(events_cm=window, close_obs=close_obs, nearest_3d=near,
                approach_samples=len(dep), net_displacement_bias_x_cm=float(net[0]),
                net_displacement_bias_depth_cm=float(net @ camera),
                mae_x_cm=float(np.abs(xyz[:,0]).mean()), mae_depth_cm=float(np.abs(dep).mean()),
                mae_xy_cm=float(np.linalg.norm(xyz[:,:2],axis=1).mean()),
                signed_mean_x_cm=float(xyz[:,0].mean()),signed_mean_depth_cm=float(dep.mean()),
                integrated_abs_x_cm_s=float(np.abs(xyz[:,0]).sum()/20),
                integrated_abs_depth_cm_s=float(np.abs(dep).sum()/20))


def source_rows(partial):
    baseline=read(V2/"holds.json")["rows"]
    geom=read(BASE/"val_geometry_generation/conditions/geometry.json")
    camera=np.asarray(geom["depth_forward_world"])
    references=read(V2/"timeline/summary.json")["results"]
    rows=[]
    for ep in EPISODES:
        ed=read(V2/"timeline"/f"expert_demo_{ep}.json")
        expert=np.asarray(ed["eef_world_m"])*100
        close=ed["expert_close_control"]+1
        assert close=={14:60,22:75,43:74}[ep]
        rows.append(dict(model="expert",stride=None,episode=ep,
                         spatial=spatial(expert,expert,close,camera), physical=baseline["expert"][str(ep)]))
        for s in (16,8,4):
            old=read(V2/"timeline"/f"stride_{s}_demo_{ep}.json")
            geo=spatial(np.asarray(old["eef_world_m"])*100,expert,close,camera)
            ref=next(r for r in references if (r["episode"],r["stride"])==(ep,s))
            end=ref["measurements"][-1]
            np.testing.assert_allclose([geo["events_cm"][str(close)]["xy"],geo["nearest_3d"]["residual_3d_cm"]],
                                       [end["xy_cm"],end["nearest_symmetric_3d_including_postclosure"]["residual_3d_cm"]])
            rows.append(dict(model="v2",stride=s,episode=ep,spatial=geo,physical=baseline[str(s)][str(ep)]))
            directory=OUT/f"stride_{s}"
            if partial and not (directory/f"result_{ep}.json").is_file():
                continue
            sim=read(directory/f"sim_{ep}_v3.json")
            eef=np.asarray(sim["eef_world_m"])
            assert eef.shape==(sim["steps"]+1,3)
            for b in sim["chunks"]:
                np.testing.assert_allclose(eef[b["j"]],b["observed_state"][:3],atol=1e-6,rtol=0)
            outcome=measured(directory,ep,"v3")
            rows.append(dict(model="v3",stride=s,episode=ep,spatial=spatial(eef*100,expert,close,camera),
                             physical=outcome))
    return rows


def summarize(rows):
    summary=[]
    for model,stride in [("expert",None),*((m,s) for s in (16,8,4) for m in ("v2","v3"))]:
        data=sorted([r for r in rows if (r["model"],r["stride"])==(model,stride)],key=lambda r:r["episode"])
        if not data:
            continue
        g=[r["spatial"] for r in data]
        phys=[r["physical"] for r in data]
        close=[x["events_cm"][str(x["close_obs"])] for x in g]
        summary.append(dict(model=model,stride=stride,episodes=[r["episode"] for r in data],
            first16_false=sum(r["false_close_first_16"] for r in phys),
            mean_close_xy=float(np.mean([i["xy"] for i in close])),
            mean_abs_close_x=float(np.mean([abs(i["dx"]) for i in close])),
            mean_abs_close_depth=float(np.mean([abs(i["depth"]) for i in close])),
            mean_path_mae_x=float(np.mean([x["mae_x_cm"] for x in g])),
            mean_path_mae_depth=float(np.mean([x["mae_depth_cm"] for x in g])),
            mean_nearest_3d=float(np.mean([x["nearest_3d"]["residual_3d_cm"] for x in g])),
            grasp=sum(r["grasp"] for r in phys),placed=sum(r["placed"] for r in phys),
            collision=sum(r["collision"] for r in phys)))
    return summary


def render(rows, groups):
    def fmt(value):
        return "无" if value is None else str(value)
    lines=["# 锁定 Val 三条演示闭环配对表","",
        "组均值按三个演示等权。收爪时单轴偏差取绝对值后再平均。路径 MAE 对每条轨迹从 obs[4] 到专家物理收爪对应观测取均值，避免正负误差抵消。",
        "","| 模型 | 步长 | 首16步误闭 / 48 | 收爪 ΔXY cm | 收爪绝对误差 X/光轴 cm | 路径 MAE X/光轴 cm | ±15步最近点3D cm | 双指抓起 / 3 | 碰撞 / 3 | 放后格 / 3 |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|"]
    for g in groups:
        num=[g["model"],g["stride"] or "原动作",g["first16_false"],f'{g["mean_close_xy"]:.2f}',
             f'{g["mean_abs_close_x"]:.2f}/{g["mean_abs_close_depth"]:.2f}',
             f'{g["mean_path_mae_x"]:.2f}/{g["mean_path_mae_depth"]:.2f}',
             f'{g["mean_nearest_3d"]:.2f}',g["grasp"],g["collision"],g["placed"]]
        lines.append("| "+" | ".join(map(str,num))+" |")
    lines += ["","同一演示的专家回放只列一次，两模型三种步长共用相同初态。物理收爪按实际指宽缩小测量，持续闭爪指令要求连续两步。"
        "连续持物步按每个 20 Hz 控制步至少一次满足双指同时触书、升高至少 2 cm 且未触桌计数，每控制步有 25 个物理子步。","",
        "| 模型 | 步长 | 演示 | 首16步误闭 | 持续闭指令步 | 物理收爪步 | 双指抓起 | 最长连续双指持物步（20 Hz） | 最高升高 cm | 碰撞 | 放后格 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        p=r["physical"]
        cols=[r["model"],r["stride"] or "原动作",r["episode"],p["false_close_first_16"],fmt(p["first_command"]),
              fmt(p["first_physical_close"]),int(p["grasp"]),p["longest_bilateral_in_air_controls"],
              f'{p["max_height_cm"]:.2f}',int(p["collision"]),int(p["placed"])]
        lines.append("| "+" | ".join(map(str,cols))+" |")
    lines += ["","空间量单位为 cm。每格 XY/Z 表示模型相对同一专家观测的水平距离及有符号高度偏差。"
              "光轴朝相机看向场景的方向，正值表示更远。路径 MAE 覆盖执行前三步专家控制后的 obs[4] 至各自专家开始物理收爪后的观测。","",
        "| 模型 | 步长 | 演示 | obs15 XY/Z | obs30 XY/Z | obs45 XY/Z | 专家收爪 XY/Z | 收爪 X/Y/Z | 收爪光轴 | ±15步最近点3D | 路径 MAE X/光轴 |",
        "|---|---:|---:|---|---|---|---|---|---:|---:|---|"]
    for r in rows:
        s=r["spatial"]; w=s["events_cm"]; c=w[str(s["close_obs"])]
        cols=[r["model"],r["stride"] or "原动作",r["episode"]]
        cols.extend(f'{w[str(t)]["xy"]:.2f}/{w[str(t)]["dz"]:+.2f}' for t in (15,30,45,s["close_obs"]))
        cols.extend([f'{c["dx"]:+.2f}/{c["dy"]:+.2f}/{c["dz"]:+.2f}',f'{c["depth"]:+.2f}',
                     f'{s["nearest_3d"]["residual_3d_cm"]:.2f}',f'{s["mae_x_cm"]:.2f}/{s["mae_depth_cm"]:.2f}'])
        lines.append("| "+" | ".join(map(str,cols))+" |")
    (OUT/"paired_tables.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    rows=source_rows(args.partial)
    groups=summarize(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.partial:
        assert len(rows)==21
        render(rows,groups)
    output=dict(demos=EPISODES,seed=173,physical_close_observations=[60,75,74],
                geometry="Signed world camera-forward = (-0.7779984,0,-0.6282663).",
                area="Post-control obs[4] through expert close observation, 20 Hz rectangular sum; per-episode MAE, group averages weight episodes equally.",
                rows=rows,groups=groups)
    write_json("paired_partial.json" if args.partial else "paired.json",output,OUT)
    print([(g["model"],g["stride"],g["episodes"],round(g["mean_close_xy"],2),round(g["mean_path_mae_depth"],2),g["grasp"],g["placed"]) for g in groups],flush=True)
