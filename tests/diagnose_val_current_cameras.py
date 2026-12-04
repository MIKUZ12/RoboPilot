"""Split the current-observation intervention into a single RGB camera at a time."""
import argparse
import time

from diagnose_val_input_swaps import BOOK, CROSS, CAMERAS, SEED, AsymmetricIDM, LiberoWindows
from diagnose_val_input_swaps import ROOT, OUT, measure, read, save

import numpy as np
import torch

DEST = OUT / "val_causal_v2/swap_current_views"


@torch.inference_mode()
def main(cross):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    DEST.mkdir(parents=True, exist_ok=True)
    val = set(map(tuple,read(OUT / "split.json")["splits"]["val"]["experts"]))
    cohort = CROSS if cross else BOOK
    assert set(cohort) <= val
    model = AsymmetricIDM(ROOT / "ckpt/OpenWAM-IDM-Mixed-CF64k")
    assert model.load_expert(OUT/"ft_v2/action_expert_step_1100.pt") == 1100
    model.pipeline.eval().requires_grad_(False)
    data = LiberoWindows(ROOT / "dataset", OUT / "split.json")
    reports = {}
    try:
        if cross:
            for _ in range(100):
                if (DEST/"summary.json").is_file():
                    break
                time.sleep(4)
            groups = [read(DEST/f"task_{task}_demo_{ep}.json") for task,ep in BOOK]
            for group in groups:
                impact = {cam: sum(abs(r["delta_wrong"]) for r in group["interventions"] if r["camera"] == cam) for cam in CAMERAS}
                if impact[CAMERAS[1]] <= impact[CAMERAS[0]]:
                    print("Cross-camera follow-up trigger absent", flush=True)
                    return
        for task,ep in cohort:
            times = (0,3) if cross else (0,2,3)
            pairs = ((0,3),(3,0)) if cross else ((0,3),(3,0),(2,3),(3,2))
            windows = {t: data.expert(task,ep,t) for t in times}
            base = {}
            for t, w in windows.items():
                base[t] = measure(model,model.encode(w.views),w.state,w.actions[:,6])
            if cross:
                previous = read(OUT/f"val_causal_v2/swap/task_{task}_demo_{ep}.json")["v2"]
                assert all(base[t]["commands"]==previous[str(t)]["commands"] for t in windows)
            else:
                previous = read(OUT/f"ft_v4/cliff/demo_{ep}.json")["rows"]
                assert all(base[t]["wrong_steps"]==previous[t]["wrong"] for t in windows)
            rows = []
            for i,j in pairs:
                current, donor = windows[i], windows[j]
                for camera in CAMERAS:
                    frames = {k:v.copy() for k,v in current.views.items()}
                    frames[camera][0] = donor.views[camera][0]
                    assert np.array_equal(frames[camera][1:],current.views[camera][1:])
                    assert all(np.array_equal(frames[k],current.views[k]) for k in CAMERAS if k!=camera)
                    y = measure(model,model.encode(frames),current.state,current.actions[:,6])
                    rows.append(dict(recipient=i,donor=j,camera=camera,delta_first=int(y["first_wrong"])-int(base[i]["first_wrong"]),
                                     delta_wrong=y["wrong_steps"]-base[i]["wrong_steps"],**y))
            record = dict(task=task,demo=ep,checkpoint_step=1100,seed=SEED,chunk=0,baseline=base,interventions=rows)
            save(DEST/f"task_{task}_demo_{ep}.json",record)
            case = f"{task}/{ep}" if cross else str(ep)
            reports[case] = {f"{i}<-{j}":{r["camera"]:[int(r["first_wrong"]),r["wrong_steps"]] for r in rows if (r["recipient"],r["donor"])==(i,j)}
                             for i,j in pairs}
            print(case,reports[case],flush=True)
    finally:
        data.close()
    save(DEST/("cross.json" if cross else "summary.json"),dict(semantics="[first step falsely closed, false closed steps out of 16]",cases=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross",action="store_true")
    main(parser.parse_args().cross)
