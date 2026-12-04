"""Summarize the same geometric and native-tick grasp criteria at matched and full horizons."""
from itertools import groupby
import json
import numpy as np
from idm_book_data import Demo, ROOT
from vta_val_reference import OUT, VAL, check_val


def read(file):
    return json.loads(file.read_text())


def score(sim,contact,n):
    trace=sim["physical_trace"][:n]
    phys=contact["per_control"][:n]
    assert all(r["ticks"]==25 for r in phys) and len(phys)==len(trace)
    elevated=[r["lift_m"]>=.02 and not r["table_contact"] for r in trace]
    held=[a and p["lifted_bilateral"] for a,p in zip(elevated,phys,strict=True)]
    span=0; any_both=False;grasp=False
    for up,good in zip(elevated,held,strict=True):
        span=span+1 if up else 0
        any_both=bool(up and (any_both or good))
        grasp |= bool(span>=3 and any_both)
    return dict(n=len(trace),grasp=grasp,hold=max((len(list(g)) for k,g in groupby(held) if k),default=0),
                height=max(r["lift_m"]*100 for r in trace),placed=any(r["task_success"] for r in trace),
                collision=any(p["peak_obstacle_n"]>=5 for p in phys),
                first_both=next((i for i,r in enumerate(held) if r),None),native_ticks=len(phys)*25)


def main():
    table=[];data=[]
    for ep in VAL:
        check_val(ep)
        pair_end=Demo(ep).length-1
        initial=None
        for name,folder,key in [
            ("expert",ROOT/"experiments/idm-asymmetric-r1/val_causal_v2/handoff/expert","expert"),
            ("GT+A",OUT/"gt_A","A"),("VTA text+A",OUT/"text","text"),("VTA empty+A",OUT/"empty","empty")]:
            sim=read(folder/f"sim_{ep}_{key}.json")
            contact=read(folder/f"contact_{ep}_{key}.json")
            if initial is None: initial=sim["initial_state"]
            np.testing.assert_allclose(sim["initial_state"],initial,atol=1e-6,rtol=0)
            assert max(contact["max_state_difference"],contact["max_width_difference_m"],contact["max_height_difference_m"])<1e-5
            full=score(sim,contact,sim["steps"]);matched=score(sim,contact,pair_end)
            assert full["grasp"]==contact["grasped"] and full["collision"]==contact["collision"] and full["placed"]==sim["summary"]["task_success"]
            row=dict(demo=ep,name=name,expert_horizon=pair_end,full=full,matched=matched)
            data.append(row)
            table.append(f'| {ep} | {name} | {full["n"]} | {int(matched["grasp"])} / {int(matched["placed"])} | {int(full["grasp"])} / {int(full["placed"])} | {full["hold"]} | {full["height"]:.2f} | {int(full["collision"])} |')
    (OUT/"paired.json").write_text(json.dumps(data,indent=2)+"\n")
    (OUT/"paired.md").write_text("# Val 配对闭环\n\n| 演示 | 策略 | 实际控制步 | 专家时限内抓起 / 放置 | 全程抓起 / 放置 | 连续双指持物步 | 最高升高 cm | 明显碰撞 |\n|---|---|---:|---|---|---:|---:|---:|\n"+"\n".join(table)+"\n")
    if (OUT/"single").exists():
        blocks={}
        for p in sorted((OUT/"single").glob("*_rgb.npz")):
            with np.load(p) as raw:
                vids={k:v.astype(float) for k,v in raw.items()}
            blocks[p.stem]={}
            for sl,name in ((slice(0,128),"agent"),(slice(128,256),"wrist")):
                v={k:x[:,:,sl] for k,x in vids.items()}
                blocks[p.stem][name]=dict(
                    frame_motion_mae={k:float(np.abs(np.diff(x,axis=0)).mean()) for k,x in v.items()},
                    text_empty_future_mae=float(np.abs(v["text"][1:]-v["empty"][1:]).mean()),
                    future_gt_mae={k:float(np.abs(v[k][1:]-v["GT"][1:]).mean()) for k in ("text","empty")})
        (OUT/"video_metrics.json").write_text(json.dumps(blocks,indent=2)+"\n")


if __name__=="__main__":
    main()
