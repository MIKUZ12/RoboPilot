"""Teacher-forced four-model translation comparison on the locked book Val windows."""
import argparse
import json

import numpy as np
import torch

from diagnose_val_spatial_offline import BASE, EPISODES, OUT as PRIOR, matched_phases, standard_segments
from eval_asymmetric_idm import TrainedBookPolicy
from idm_book_data import Demo, HORIZON, SEED, write_json
from idm_book_policy import FrozenIDM


OUT = BASE / "val_geometry_generation/models"
ARMS = ("A", "B2", "v2", "v3")


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def predict(arm):
    assert arm in ("A", "B2", "v3")
    locked = read(BASE/"zero_diagnosis/panel/independent_val.json")["windows"]
    assert set(EPISODES) == {r["episode"] for r in locked if r["kind"] == "val_far"}
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    outdir = OUT/arm
    outdir.mkdir(parents=True, exist_ok=True)
    if arm == "v3":
        policy = TrainedBookPolicy(BASE/"ft_v3/action_expert_step_0450.pt")
        assert policy.step == 450 and policy.model.adapter_spec == {"first_block": 15, "rank": 8}
        assert len(policy.model.pipeline.policy_variant.packed_block_stack.packed_blocks) == 30
    else:
        policy = FrozenIDM()
        policy.rt.pipeline.eval().requires_grad_(False)
    for ep in EPISODES:
        example = Demo(ep)
        prior = read(PRIOR/f"demo_{ep}.json")
        rows = []
        for row in prior["rows"]:
            start = row["start"]
            assert row["episode"] == ep
            truth = example.actions[start+1:start+1+HORIZON]
            np.testing.assert_array_equal(truth[:, :3], row["expert"])
            assert (truth[:, 6] < 0).all()
            z = policy.encode(example.current(start), example.future_views(start))
            pred = policy.infer(z, example.proprio[start], arm, start//HORIZON)
            rows.append(dict(episode=ep, start=start, expert=row["expert"], prediction=pred[:, :3].tolist()))
        write_json(f"demo_{ep}.json", dict(first_close=prior["first_close"], rows=rows), outdir)
        print(arm,ep,len(rows),flush=True)
    if arm in ("A","B2"):
        assert (policy.mask_calls > 0) == (arm == "B2")
    write_json("runtime.json",dict(arm=arm,seed=SEED,chunk_index="start//16",
        weight="ft_v3/action_expert_step_0450.pt + base" if arm=="v3" else "OpenWAM-IDM-Mixed-CF64k",
        future_wrist_visible=arm=="A",video_lora=policy.model.adapter_spec if arm=="v3" else None,
        mask_profile_calls=getattr(policy,"mask_calls",None)),outdir)


def summarize():
    direction = np.asarray(read(OUT.parent/"conditions/geometry.json")["depth_forward_world"])
    np.testing.assert_allclose(np.linalg.norm(direction),1,atol=1e-8)
    # Rotate into a world-coordinate basis whose first component is camera-forward.
    # The remaining components are orthogonal and used only to reuse the same panel code.
    u = np.eye(3)[np.argmin(np.abs(direction))]
    u = u-u.dot(direction)*direction
    u /= np.linalg.norm(u)
    basis=np.column_stack([direction,u,np.cross(direction,u)])
    models={}
    for arm in ARMS:
        root = PRIOR if arm == "v2" else OUT/arm
        rows = [r for ep in EPISODES for r in read(root/f"demo_{ep}.json")["rows"]]
        local = [dict(r,prediction=(np.asarray(r["prediction"])@basis).tolist(),
                        expert=(np.asarray(r["expert"])@basis).tolist()) for r in rows]
        result={}
        for name,panel in (("world",rows),("camera",local)):
            primary=[r for r in panel if (r["start"]-3)%HORIZON == 0]
            assert len(primary)==11
            matched=matched_phases(panel)
            assert matched["unique_actions"]==116
            result[name]=dict(primary=standard_segments(primary),matched=matched["segments"])
        result["late_depth_ratio_by_episode"] = {}
        for ep in EPISODES:
            sample = [r for r in local if r["episode"]==ep]
            primary = [r for r in sample if (r["start"]-3)%HORIZON==0]
            result["late_depth_ratio_by_episode"][ep] = dict(
                primary=standard_segments(primary)["8-15"]["axis_projection_ratio"][0],
                matched=matched_phases(sample)["segments"]["8-15"]["axis_projection_ratio"][0])
        if arm=="v2":
            old=read(PRIOR/"summary.json")
            for panel, data in (("primary",old["primary"]),("matched",old["matched"]["segments"])):
                for seg,r in data.items():
                    for key in ("mae","bias","axis_projection_ratio","vector_projection_ratio"):
                        np.testing.assert_array_equal(result["world"][panel][seg][key],r[key])
        models[arm]=result
    write_json("summary.json",dict(episodes=EPISODES,seed=SEED,noise_chunk="start//16",optical_forward=direction.tolist(),
        primary_blocks=11,matched_target_actions=116,models=models,
        scope="camera axes[0] is signed physical forward (depth). Camera basis axes 1 and 2 are arbitrary tangents. V2 reuses previous immutable offline predictions.",
        configs=dict(A="Frozen Mixed-CF64k unmasked dual future",B2="Frozen Mixed-CF64k masked future wrist",
                     v2="step 1100 masked, action expert",v3="step 450 masked, action expert + rank 8 video LoRA blocks 15..29 zero-based")),OUT)
    lines = ["# 抓书 Val 四模型动作对照", "",
        "三条演示 14、22、43，种子 173。数字为归一化平移动作在世界坐标 X/Y/Z 上的误差及步幅比，偏差取预测减专家。"
        "光轴步幅比通过把预测与专家净动作分别投影到向场景的实际光轴后计算。1 为沿参考方向等长。", "",
        "11 个不重叠完整接近块覆盖 176 个专家动作。时间匹配面板在相同 116 个专家动作上比较预测起点，尾段两个 4 步分段各比较一次。", "",
        "| 面板 | 模型 | 块内步 | 预测动作数 | XYZ MAE | XYZ 有符号偏差 | XYZ 步幅比 | 三维投影步幅比 | 光轴步幅比 |",
        "|---|---|---|---:|---|---|---|---:|---:|"]
    for panel, label in (("primary","非重叠"),("matched","同物理时刻")):
        for arm, result in models.items():
            for segment, metric in result["world"][panel].items():
                xyz = [" / ".join(f"{value:.3f}" for value in metric[key])
                       for key in ("mae", "bias", "axis_projection_ratio")]
                depth = result["camera"][panel][segment]["axis_projection_ratio"][0]
                cells = [label, arm, segment, str(metric["n_actions"]), *xyz,
                         f"{metric['vector_projection_ratio']:.3f}", f"{depth:.3f}"]
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "A 和冻结 B2 使用相同基础权重，只有未来腕图键的可见性不同。"
                  "v2 为 1,100 步动作专家，v3 为 450 步动作专家与视频后 15 层 rank-8 LoRA。"
                  "三种遮蔽模型均保留当前双视角与 8 维本体。", "", "[结构化结果、光轴和逐演示统计](summary.json)", ""])
    (OUT/"three_axis_comparison.md").write_text("\n".join(lines))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("arm",choices=("A","B2","v3","summary"))
    arm=ap.parse_args().arm
    if arm=="summary":
        summarize()
    else:
        predict(arm)
