"""Fixed book validation panel and training-start audit. All model calls are inference-only."""
from collections import Counter
import json
import sys

import h5py
import mujoco
import numpy as np
import torch

from idm_book_data import RAW, first_close, write_json
from idm_book_sim import local_model
from smoke_asymmetric_idm import AsymmetricIDM, LiberoWindows, ROOT, OUT

DEST = OUT/"zero_diagnosis/panel"


def read(path):
    return json.loads(path.read_text())


def episode_geometry(group):
    """Forward recorded generalized coordinates without stepping the dynamics or rendering."""
    model = mujoco.MjModel.from_xml_string(local_model(group.attrs["model_file"]))
    data = mujoco.MjData(model)
    pads = [model.geom(f"gripper0_finger{i}_pad_collision").id for i in (1, 2)]
    book = model.body("black_book_1_main").id
    book_collisions = set(np.flatnonzero((model.geom_bodyid == book) & (model.geom_contype != 0)))
    assert book_collisions
    distances, contacts = [], []
    for state in group["states"][:]:
        assert len(state) == 1 + model.nq + model.nv
        data.time = state[0]
        data.qpos[:] = state[1:1 + model.nq]
        data.qvel[:] = state[1 + model.nq:]
        mujoco.mj_forward(model, data)
        distances.append(float(np.linalg.norm(data.geom_xpos[pads].mean(axis=0) - data.xpos[book])))
        contacts.append(any((int(a) in pads and int(b) in book_collisions) or
                            (int(b) in pads and int(a) in book_collisions)
                            for a, b in zip(data.contact.geom1, data.contact.geom2)))
    return np.asarray(distances), np.asarray(contacts)


def preparation():
    split = read(OUT/"split.json")
    ids = {name:[ep for task,ep in part["experts"] if task == 9] for name,part in split["splits"].items()}
    families = {p["demo"]:p["family"] for p in split["parents"].values() if p["task"] == 9}
    for other in ("train", "test"):
        assert not {tuple(families[i]) for i in ids["val"]} & {tuple(families[i]) for i in ids[other] if i in families}
    schedule = {}
    for tag,limit in (("v2",1100), ("v3",450)):
        updates = read(OUT/("ft_"+tag)/"schedule.json")["updates"][:limit]
        schedule[tag] = Counter((r["episode"],r["start"]) for u in updates for r in u if r["task"] == 9 and r["source"] == "real_demo")
    old = {(x["episode"],x["start"]) for x in read(OUT/"ft60/val_panel.json") if x["task"] == 9 and x["source"]=="real_demo"}
    panel = []
    with h5py.File(RAW) as h:
        for ep in ids["val"]:
            g = h[f"data/demo_{ep}"]
            dist,contact = episode_geometry(g)
            labels = g["actions"][1:,-1]
            c = int(np.flatnonzero(labels>0)[0])
            physical = int(np.flatnonzero(contact)[0])
            # End the future at first pad contact where possible. Keep the initial frame
            # contact-free, include labels of both signs and separate from the old Val panel.
            starts = [t for t in range(max(1,c-15), c) if t < physical and not contact[t] and dist[t] < dist[0]
                      and (ep,t) not in old and 0 < sum(labels[t:t+16] > 0) < 16]
            near = min(starts,key=lambda t:(abs(t+16-physical), abs(t+8-c), t))
            assert (ep,0) not in old and (labels[:16]<0).all() and not contact[:17].any()
            for kind,t in (("val_far",0),("val_cross",near)):
                panel.append(dict(split="val",kind=kind,task=9,episode=ep,start=t,family=families[ep],
                       first_positive_action=c,first_recorded_pad_contact=physical,start_contact=bool(contact[t]),
                       start_distance_cm=100*dist[t], min_window_distance_cm=100*dist[t:t+17].min(),
                       first_gt_close_in_window=first_close(g["actions"][t+1:t+17])))
        for ep in ids["train"]:
            g = h[f"data/demo_{ep}"]
            assert (g["actions"][1:17,-1]<0).all()
            panel.append(dict(split="train",kind="train_far",task=9,episode=ep,start=0,
                              v2_exact_draws=schedule["v2"][ep,0],v3_additional_exact_draws=schedule["v3"][ep,0],
                              v2_parent_draws=sum(n for (d,_),n in schedule["v2"].items() if d==ep),
                              v3_additional_parent_draws=sum(n for (d,_),n in schedule["v3"].items() if d==ep)))
    write_json("manifest.json",dict(task=9,seed=173,previous_val_windows=sorted(old),windows=panel,
               control_alignment="HDF5 observation t -> labels actions[t+1:t+17]",
               near_window="start before first recorded fingerpad/book contact, contains first close; choose end closest to physical contact",
               contact_resolution="20 Hz saved MuJoCo states"), DEST)
    return panel


def summarize(rows):
    result={}
    for name in sorted({r["model"] for r in rows}):
        for kind in ("val_far","val_cross","train_far","train_exact","train_other"):
            def match(r):
                if kind in ("train_exact","train_other"):
                    seen=r.get("v2_exact_draws",0)+(r.get("v3_additional_exact_draws",0) if name=="v3" else 0)
                    return r["kind"]=="train_far" and bool(seen)==(kind=="train_exact")
                return r["kind"]==kind
            selection=[r for r in rows if r["model"]==name and match(r)]
            if not selection:
                continue
            truth=np.array([r["truth"] for r in selection])
            pred=np.array([r["prediction"] for r in selection])
            wrong=(truth<0)&(pred>0)
            result[name+"/"+kind]=dict(windows=len(selection),step0_false_close=int(wrong[:,0].sum()),
                any_false_close_blocks=int(wrong.any(axis=1).sum()),sustained_close_at0=int(sum(r["predicted_first_sustained_close"]==0 for r in selection)),
                false_close_steps=int(wrong.sum()),true_open_steps=int((truth<0).sum()),
                false_open_steps=int(((truth>0)&(pred<=0)).sum()),true_closed_steps=int((truth>0).sum()),
                gripper_mae=float(np.abs(truth-pred).mean()))
    return result


def report_panel():
    manifest=read(DEST/"manifest.json")
    old_episodes={ep for ep,_ in manifest["previous_val_windows"]}
    prev=read(OUT/"ft60/val_panel.json")
    cf_book={w["episode"] for w in prev if w["task"]==9 and w["source"]=="counterfactual_dynamics"}
    cf=ROOT/"dataset/LIBERO-CF64k"
    sample_context={r["sample_id"]:r["context_id"] for r in map(json.loads,(cf/"samples.jsonl").read_text().splitlines()) if r["sample_id"] in cf_book}
    context_parent={r["context_id"]:r["parent_id"] for r in map(json.loads,(cf/"contexts.jsonl").read_text().splitlines()) if r["context_id"] in sample_context.values()}
    parents=read(OUT/"split.json")["parents"]
    cf_provenance=[dict(sample=s,context=c,parent=context_parent[c],episode=parents[str(context_parent[c])]["demo"]) for s,c in sample_context.items()]
    old_episodes.update(r["episode"] for r in cf_provenance)
    fresh=[w for w in manifest["windows"] if w["split"]=="val" and w["episode"] not in old_episodes]
    write_json("independent_val.json",dict(windows=fresh,prior_val_book_parents=sorted(old_episodes),prior_cf_provenance=cf_provenance,
               families=sorted({tuple(w["family"]) for w in fresh}),
               scope="parents absent from the previous expert and CF selection windows; all belong to one conservative reset family"),DEST)
    result=DEST/"results.json"
    if result.is_file():
        rows=read(result)["rows"]
        filtered=[r for r in rows if r["split"]=="train" or r["episode"] not in old_episodes]
        write_json("summary.json",dict(all_five_val_and_train=summarize(rows),
                   three_fresh_val_and_train=summarize(filtered)),DEST)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(173)
    panel=preparation()
    report_panel()
    print("MANIFEST",len(panel),flush=True)
    data=LiberoWindows(ROOT/"dataset",OUT/"split.json")
    try:
        policy=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        policy.pipeline.eval()
        encoded=[]
        with torch.no_grad():
            for spec in panel:
                w=data.expert(9,spec["episode"],spec["start"])
                encoded.append((spec,policy.encode(w.views),w.state,w.actions))
        rows=[]
        for tag,step in (("B2",0),("v2",1100),("v3",450)):
            if step:
                checkpoint=OUT/("ft_"+tag)/f"action_expert_step_{step:04d}.pt"
                assert policy.load_expert(checkpoint)==step
                policy.pipeline.eval()
            # Prioritize pre-registered validation and known exact train exposures.
            ordered=sorted(encoded,key=lambda x:(x[0]["split"]=="train",-x[0].get("v2_exact_draws",0),x[0]["episode"]))
            for spec,z,state,actions in ordered:
                if tag=="B2" and spec["split"]=="train":
                    continue
                pred=policy.infer(z,state,seed=173)
                rows.append(dict(**spec,model=tag,truth=actions[:,-1].tolist(),prediction=pred[:,-1].tolist(),
                                 predicted_first_sustained_close=first_close(pred)))
                write_json("results.json",dict(rows=rows,summary=summarize(rows)),DEST)
                if len(rows)%10==0:
                    print("READOUT",len(rows),tag,flush=True)
        report_panel()
        print("COMPLETE",summarize(rows),flush=True)
    finally:
        data.close()


if __name__=="__main__":
    if sys.argv[1:]==["--summarize"]:
        report_panel()
    else:
        main()
