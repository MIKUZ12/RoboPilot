"""Control book expert phase at t=1 and mid-approach, with the same reset seed as the primary panel."""
import numpy as np
import torch

from diagnose_book_start_panel import AsymmetricIDM, LiberoWindows, ROOT, OUT, DEST, read, write_json, first_close


def main():
    torch.set_num_threads(4)
    torch.manual_seed(173)
    data=LiberoWindows(ROOT/"dataset",OUT/"split.json")
    try:
        specs=[]
        for row in read(DEST/"independent_val.json")["windows"]:
            if row["kind"]!="val_far":
                continue
            latest=row["first_positive_action"]-16
            for kind,t in (("one_step_later",1),("mid_approach",latest//2)):
                specs.append(dict(episode=row["episode"],start=t,group=kind))
        write_json("within_parent_time_manifest.json",dict(seed=173,windows=specs),DEST)
        model=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        cached=[]
        with torch.no_grad():
            for spec in specs:
                w=data.expert(9,spec["episode"],spec["start"])
                assert np.all(w.actions[:,6]<0)
                cached.append((spec,model.encode(w.views),w))
        rows=[]
        for tag,step in (("v2",1100),("v3",450)):
            model.load_expert(OUT/("ft_"+tag)/f"action_expert_step_{step:04d}.pt")
            model.pipeline.eval()
            for spec,z,w in cached:
                p=model.infer(z,w.state,seed=173)
                rows.append(dict(**spec,model=tag,first_close=first_close(p),first_prediction=float(p[0,6]),
                                 false_close_steps=int((p[:,6]>0).sum()),mae=float(np.abs(p[:,6]-w.actions[:,6]).mean())))
                write_json("within_parent_time.json",dict(rows=rows),DEST)
        print("COMPLETE",rows,flush=True)
    finally:
        data.close()


if __name__=="__main__":
    main()
