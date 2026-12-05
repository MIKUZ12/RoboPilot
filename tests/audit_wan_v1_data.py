"""Read only admitted Train rows and the sealed Val condition arrays for V1."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
V0 = ROOT / "experiments/wan-robomaster-v0-fm-j7pJHGPN"
CANON = ROOT / "experiments/wan-robomaster-canonical-65xMcyhM"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(row):
    path = Path(row["path"]).resolve(strict=True)
    source = row["source"]
    assert path.parent == CANON / source
    task, episode = row["task"], row["episode"]
    with h5py.File(path) as f:
        provenance = json.loads(f.attrs["provenance"])
        assert (provenance["source"], provenance["task"], provenance["episode"]) == (source, task, episode)
        actions = f["actions"][:]
        commands = actions[:, -1]
        n = row["frames"]
        assert actions.shape == (n - 1, 7) and np.isfinite(actions).all()
        if source == "expert":
            raw = Path(row["raw"]).resolve(strict=True)
            assert raw.parent == ROOT / "dataset/libero_10"
            with h5py.File(raw) as orig:
                assert np.array_equal(orig[f"data/demo_{episode}/actions"][1:n], actions), (path, "expert offset")
        else:
            assert n == 129 and provenance["fork_hash"] == row["fork_hash"]
        starts = np.array([w[0] for w in row["windows"]], dtype=int)
        uv = f["arm_uv"][:]
        assert np.isfinite(uv).all()
        idx = starts[:, None] + np.arange(16)
        seq = commands[idx]
        uncertain = np.any(np.abs(seq) < 1e-6, axis=1)
        flips = np.sum(np.diff(np.sign(seq), axis=1) != 0, axis=1)
        valid = ~uncertain & (flips <= 1)
        event = flips == 1
        closed = seq[:, 0] > 0
        category = np.where(event, np.where(closed, 3, 2), closed.astype(int))
        delta = np.linalg.norm(f["arm_xyz"][:][idx + 1] - f["arm_xyz"][:][starts, None], axis=-1)
        stationary = np.max(delta, axis=1) < .01
        width = np.abs(f["proprio"][:, -2:]).sum(axis=-1)
        response = []
        for t in np.flatnonzero(np.diff(np.sign(commands))) + 1:
            sign = -np.sign(commands[t])
            end = min(t + 16, len(commands))
            later = np.flatnonzero(commands[t:end] != commands[t])
            if len(later):
                end = t + int(later[0])
            hits = np.flatnonzero(sign * (width[t+1:end+1] - width[t]) >= .001)
            response.append([int(commands[t] > 0), int(hits[0])+1 if len(hits) else None])
        return dict(source=source, task=task, episode=episode, windows=len(starts), legal=int(valid.sum()),
                    multiple=int((flips > 1).sum()), uncertain=int(uncertain.sum()), commands=np.unique(commands).tolist(),
                    grip_counts=np.bincount(category[valid], minlength=4).tolist(),
                    stationary_event=int((stationary & valid & event).sum()), response=response,
                    object_name=row.get("object_name"), valid_starts=starts[valid].tolist(),
                    categories=category[valid].tolist(), stationary=stationary[valid].tolist())


def audit(out):
    index = json.loads((V0/"train_index.json").read_text())
    assert Path(index["source"]).resolve() == CANON/"train_manifest.json"
    assert digest(CANON/"train_manifest.json") == index["manifest_sha256"]
    rows = index["records"]
    assert Counter(r["source"] for r in rows) == {"cf": 3399, "expert": 442}
    manifest = json.loads((CANON/"train_manifest.json").read_text())
    assert manifest["split"] == "train" and manifest["admitted"]
    admitted = {(r["source"], r["task"], r["episode"], r["sha256"]) for fork in manifest["forks"] for r in fork["branches"]}
    admitted.update((r["source"], r["task"], r["episode"], r["sha256"]) for r in manifest["experts"] if r["valid_windows"])
    assert len(admitted) == len(rows) and admitted == {(r["source"],r["task"],r["episode"],r["sha256"]) for r in rows}
    val = json.loads((V0/"Val-v0-frozen/manifest.json").read_text())
    assert val["version"] == "Val-v0-frozen" and val["completed"] and len(val["cases"]) == 12
    train_episodes = {(r["task"], r["episode"]) for r in rows if r["source"] == "expert"}
    panel = []
    for case in val["cases"]:
        task, demo, kind = case["task"], case["demo"], case["kind"]
        assert (task,demo) not in train_episodes
        pads = []
        for i, route in enumerate(case["routes"]):
            p = V0/"Val-v0-frozen"/f"{kind}_{task}_{demo}_{i}.npz"
            assert digest(p) == route["sha256"]
            with np.load(p, allow_pickle=False) as data:
                a = data["pad"]
                assert a.shape == (route["frames"],3) and np.isfinite(a).all()
                pads.append(a)
        info = dict(task=task, demo=demo, kind=kind, lengths=list(map(len,pads)))
        if kind == "path":
            i, j = case["carry_span"]
            sep = np.linalg.norm(pads[0] - pads[1],axis=1)
            cm = 100 * float(sep[i:j+1].max())
            assert cm >= 10 and np.isclose(cm,case["requested_max_3d_cm"])
            assert np.all(sep[:i]==0) and np.all(sep[j+1:]==0)
            info.update(max_pad_separation_cm=cm, sealed_pad_projection_px=case["requested_max_2d_px"])
            assert info["sealed_pad_projection_px"] >= 4
        panel.append(info)
    (out/"val_eef_contract.json").write_text(json.dumps(panel, indent=2))
    with ThreadPoolExecutor(8) as workers:
        records = list(workers.map(inspect, rows))
    stats = {}
    for src in ("cf","expert"):
        selected=[r for r in records if r["source"]==src]
        stats[src]={k:sum(r[k] for r in selected) for k in ("windows","legal","multiple","uncertain","stationary_event")}
        stats[src]["command_values"] = sorted({v for r in selected for v in r["commands"]})
        stats[src]["grip_counts"]=np.sum([r["grip_counts"] for r in selected],axis=0).tolist()
        for sign in range(2):
            lags=[lag for r in selected for s,lag in r["response"] if s==sign]
            ok=[v for v in lags if v is not None]
            stats[src][("open","close")[sign]]={"events":len(lags),"response_ge_1mm":len(ok),"median_steps":float(np.median(ok)) if ok else None}
    (out/"data_contract.json").write_text(json.dumps(stats,indent=2))
    with (out/"train_windows.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    print(json.dumps(stats,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    audit(parser.parse_args().out)
