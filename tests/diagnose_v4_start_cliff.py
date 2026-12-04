"""Evaluate the selected v2 checkpoint at consecutive starts of three locked Val demos."""
import argparse
import h5py
import numpy as np
import torch

from diagnose_book_start_panel import AsymmetricIDM, LiberoWindows, ROOT, OUT, DEST, read, write_json

RESULT = OUT/"ft_v4"/"cliff"
GRID = [0,2,4,6,8,10,12,16,20]

def summarize():
    report={}
    for ep in (14,22,43):
        rows=read(RESULT/f"demo_{ep}.json")["rows"]
        assert [r["t"] for r in rows]==list(range(21))
        wrong=np.array([r["wrong"] for r in rows])
        normal=np.flatnonzero(wrong==0)
        t_stable=next((t for t in range(21) if not wrong[t:].any()),None)
        stats={}
        if t_stable is not None:
            for key,group in (("before",rows[:t_stable]),("at_or_after",rows[t_stable:])):
                values=np.array([[r["arc_cm"],r["net_cm"],r["z_cm"],*r["finger_mm"]] for r in group])
                stats[key]=dict(n=len(group),mean=values.mean(0).tolist(),
                                minimum=values.min(0).tolist(),maximum=values.max(0).tolist())
        report[ep]=dict(grid_closed=[int(wrong[t]) for t in GRID],closed_by_t=wrong.tolist(),
                        first_all_open=int(normal[0]) if len(normal) else None,
                        stable_all_open_through_20=t_stable,
                        mixed=[int(t) for t in np.flatnonzero((wrong>0)&(wrong<16))],phase=stats)
    write_json("summary.json",dict(grid=GRID,measurements=["arc_cm","net_cm","z_cm","left_qpos_mm","right_qpos_mm"],
                                   episodes=report,seed=173,checkpoint_step=1100),RESULT)
    print(report)

def run(episode):
    torch.set_num_threads(4)
    torch.manual_seed(173)
    locked={r["episode"] for r in read(DEST/"independent_val.json")["windows"]}
    assert episode in locked and locked=={14,22,43}
    data=LiberoWindows(ROOT/"dataset",OUT/"split.json")
    try:
        model=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        assert model.load_expert(OUT/"ft_v2/action_expert_step_1100.pt")==1100
        model.pipeline.eval().requires_grad_(False)
        with h5py.File(data.paths[9]) as f:
            obs=f[f"data/demo_{episode}/obs"]
            positions=obs["ee_pos"][:]
        mask=read(DEST/"results.json")["rows"]
        saved=next(r for r in mask if r["model"]=="v2" and r["episode"]==episode and r["kind"]=="val_far")
        saved1=next(r for r in read(DEST/"within_parent_time.json")["rows"] if r["model"]=="v2" and r["episode"]==episode and r["start"]==1)
        starts=list(dict.fromkeys(GRID+list(range(21))))
        path=RESULT/f"demo_{episode}.json"
        rows={}
        for t in starts:
            w=data.expert(9,episode,t)
            assert (w.actions[:,6]<0).all()
            if t==0:
                pred=np.array(saved["prediction"]); wrong=int((pred>0).sum()); first=float(pred[0])
            elif t==1:
                wrong=saved1["false_close_steps"]; first=saved1["first_prediction"]
            else:
                pred=model.infer(model.encode(w.views),w.state,seed=173)[:,6]
                wrong=int((pred>0).sum()); first=float(pred[0])
            pos=positions[t:t+17]
            arc=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()*100)
            rows[t]=dict(t=t,wrong=wrong,first_command=first,q=w.state.tolist(),
                         arc_cm=arc,net_cm=float(np.linalg.norm(pos[-1]-pos[0])*100),
                         z_cm=float(w.state[2]*100),finger_mm=(w.state[-2:]*1000).tolist())
            write_json(path.name,dict(episode=episode,rows=[rows[i] for i in sorted(rows)]),RESULT)
            print(episode,t,wrong,round(arc,2),flush=True)
    finally:
        data.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("episode",choices=("14","22","43","summary"))
    val=parser.parse_args().episode
    if val=="summary": summarize()
    else: run(int(val))
