"""Assemble the immutable final Train index, retry defaults and true replay additions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import sqlite3

import h5py
import numpy as np
from PIL import Image,ImageDraw

from v21_inherit_intent_index import (
    Index, add_episode, compact, connect, digest, read, replay_physical_id, write_csv,
)
from v21_portable_finalize_index import get_geometry, path_record
from v21_visualize_mode_compatibility import overlay, mixed_text, BG, CYAN, GOLD


def seam_crosses(xy,before,after):
    # Test only the new join. Original crossings can encode depth, orientation or task structure.
    a,b = xy[before],xy[after]
    direction = b-a
    for i in range(len(xy)-1):
        if before-1 <= i <= after:
            continue
        c,d = xy[i:i+2]
        def side(p,q):
            return p[0]*q[1] - p[1]*q[0]
        if (side(direction,c-a)*side(direction,d-a)<0
                and side(d-c,a-c)*side(d-c,b-c)<0):
            return True
    return False


def retry_defaults(db, episodes, out):
    table=[]
    files=out/"retry_overlays"
    files.mkdir(exist_ok=True)
    rows=db.execute("""SELECT o.*,p.path AS simplified FROM operation o
               JOIN path_variant p ON p.operation_id=o.id AND p.variant='simplified_retry_intent'
               WHERE o.pool='same_target_retry_overlay'""").fetchall()
    for o in rows:
        r=episodes[o["episode_id"]]
        proof=json.loads(o["provenance"])
        start,end=o["start"],o["end"]
        before,after=proof["seam"]
        original=np.asarray(json.loads(o["path"]))
        condensed=np.asarray(json.loads(o["simplified"]))
        _,_,xyz,uv,valid,_=get_geometry(r)
        real=uv[start:end+1];i,j=before-start,after-start
        combined=np.concatenate((real[:i+1],real[j:]))
        assert valid[start:end+1].all() and proof["source_has_physically_verified_final_grasp"]
        assert np.allclose(condensed,path_record(combined),atol=1e-4,rtol=0)
        assert np.allclose(original[[0,-1]],condensed[[0,-1]],atol=1e-4,rtol=0)
        arc=lambda p:float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
        crossing=seam_crosses(real,i,j)
        keep=not crossing and arc(combined)<arc(real)
        if keep:
            db.execute("""INSERT INTO path_variant VALUES (?,?,?,?)""",
                       (o["id"],"original_execution",o["path"],"reference_only"))
            db.execute("UPDATE operation SET path=?,provenance=? WHERE id=?",
                       (o["simplified"],compact(proof|dict(default_path="simplified_intent",execution_unchanged=True)),o["id"]))
        with h5py.File(r["path"],"r") as f:
            front=f["agentview_rgb"][start]
            wrist=f["eye_in_hand_rgb"][after]
        panel=Image.new("RGB",(1050,425),BG)
        d=ImageDraw.Draw(panel)
        text=f"{r['source']} / Task {r['task']} Demo {r['episode']}  obs[{start},{end}]  GRASP / {o['object_id']} / CLOSE"
        mixed_text(d,(12,10),text,21,"white")
        for k,(name,rgb,path) in enumerate((("原始执行轨迹",front,real),("简化意图轨迹",front,combined),("复位后真实腕图",wrist,None))):
            x=10+350*k
            mixed_text(d,(x,45),name,18,CYAN if k==0 else GOLD)
            panel.paste(overlay(rgb,path,None,None,325,False),(x,72))
        mixed_text(d,(12,403),"完整视频和动作保留 · 采用简化条件" if keep else "完整视频和动作保留 · 使用原条件",17,"white")
        image=files/f"{r['source']}_task{r['task']}_demo{r['episode']}_{start}.jpg"
        panel.save(image,quality=94)
        table.append(dict(operation=o["id"],source=r["source"],task=r["task"],episode=r["episode"],object=o["object_id"],
                          original_arc_px=arc(real),intent_arc_px=arc(combined),join_px=float(np.linalg.norm(uv[before]-uv[after])),
                          join_m=float(np.linalg.norm(xyz[before]-xyz[after])),join_adds_crossing=crossing,
                          default="simplified_intent" if keep else "original_execution",overlay=str(image)))
    write_csv(out/"retry_paths.csv",table)
    return table


def extend_replay(db,episodes,manifest):
    ix=Index(db,episodes)
    seen={r["physical_episode_id"] for r in episodes.values()}
    kept=[]
    for replay in manifest["accepted"]:
        parent=episodes[replay["row"]]
        assert parent["source"]=="expert" and (parent["task"],parent["episode"])==(replay["task"],replay["episode"])
        with h5py.File(replay["file"],"r") as f:
            identity=replay_physical_id(replay,f)
            rgb_uv=f["arm_uv"][:]
            frames=len(rgb_uv)
            assert np.array_equal(f["frame_index"][:],np.arange(frames)) and len(f["actions"])==frames-1
            assert f.attrs["episode_train_source"]==replay["episode"]
            assert f.attrs["observation_transition"]=="obs[t] -> actions[t] -> obs[t+1]"
        if identity in seen:
            continue
        seen.add(identity)
        rid=max(episodes)+1
        row=dict(source="reverse",row=rid,task=replay["task"],episode=replay["episode"],frames=frames,
                 fork_hash=replay["initial_fingerprint"],path=replay["file"],physical_episode_id=identity,
                 parent_physical_episode_id=parent["physical_episode_id"],origin="executed_final_train_replay")
        episodes[rid]=row
        add_episode(db,rid,row)
        s,e=replay["operation"]
        mode=replay["mode"]
        closer=mode=="MOVE_CLOSED"
        grip="CLOSE" if closer else "OPEN"
        obj=replay["object"] if closer else None
        prov=dict(source="real_osc_replay",parent_id=parent["physical_episode_id"],video=replay["video"])
        oid=f"{rid}:reverse_complete"
        ix.operation(oid,rid,"reverse_real",s,e,grip,mode,replay["path"],None,obj,prov)
        ix.supervision(oid,list(range(s,e-15)),16,"ready")
        for length in (16,32,48,64):
            for first in range(s,e-length+1):
                last=first+length
                if (first,last)==(s,e):
                    continue
                oid=f"{rid}:reverse_{first}_{last}"
                ix.operation(oid,rid,"reverse_local",first,last,grip,mode,path_record(rgb_uv[first:last+1]),None,obj,prov)
                ix.supervision(oid,list(range(first,last-15)),16,"ready")
        kept.append(dict(rid=rid,task=row["task"],episode=row["episode"],mode=mode,controls=e-s,
                         full_windows=e-s-15,end_error_m=replay["end_m"],p95_error_m=replay["p95_m"],video=replay["video"]))
    db.executemany("INSERT INTO physical_window VALUES(?,?,?,0)",sorted(ix.physical["reverse"]))
    return kept


def index_final(inherited,out,replay):
    target=out/"operations.sqlite"
    if target.exists():
        raise FileExistsError(target)
    manifest=read(inherited/"manifest.json")
    assert digest(inherited/"operations.sqlite")==manifest["index_sha256"]
    shutil.copyfile(inherited/"operations.sqlite",target)
    with sqlite3.connect(target) as db:
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        episodes={rid:json.loads(r) for rid,r in db.execute("SELECT id,record FROM episode")}
        retry=retry_defaults(db,episodes,out)
        expanded=extend_replay(db,episodes,read(replay))
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        physical=[dict(source=s,length=n,windows=c,historical=h) for s,n,c,h in db.execute("""
            SELECT source,length,count(*),sum(historical) FROM physical_window p JOIN episode e ON e.id=p.episode_id
            GROUP BY source,length ORDER BY source,length""")]
    assert sum(x["historical"] for x in physical)==142791
    if expanded:
        write_csv(out/"reverse_ready.csv",expanded)
    result=dict(format="v21-final-v1",data=str(target),sha256=digest(target),split="Train",training_started=False,
                inherited_data=str(inherited/"manifest.json"),full_physical=physical,reverse_source=str(replay),
                retry_simplified=sum(x["default"]=="simplified_intent" for x in retry),
                reverse_accepted=len(expanded),reverse_new_windows=sum(x["full_windows"] for x in expanded))
    (out/"dataset_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inherited",type=Path);p.add_argument("out",type=Path);p.add_argument("replay",type=Path)
    a=p.parse_args()
    index_final(a.inherited,a.out,a.replay)
