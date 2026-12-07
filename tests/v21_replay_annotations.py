"""Add independent Replay text and real endpoint windows to the sealed Train index."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sqlite3

import h5py
import numpy as np

from v21_inherit_intent_index import ENDPOINT_TAIL_STATUS, TAILS, Index, InheritedWindows, digest, read, write_csv
from v21_portable_intent_audit import object_phrase
from v21_portable_finalize_index import path_record
from wan_robomaster_v0_data import split

SCALES = (16, 32, 48, 64)
TEXT_ONLY = dict(min_net_m=.015, min_screen_px=3., dominance=1.25, progression=.55)
PHRASES = {
    "lift": ("Lift the open gripper.", "Lift the {object} while keeping it grasped."),
    "lower": ("Lower the open gripper.", "Lower the {object} while keeping it grasped."),
    "left": ("Move the open gripper to the left in the external camera view.",
             "Move the {object} to the left in the external camera view while keeping it grasped."),
    "right": ("Move the open gripper to the right in the external camera view.",
              "Move the {object} to the right in the external camera view while keeping it grasped."),
    "withdraw": ("Withdraw the open gripper from the released object.", None),
}


def directional_label(xyz, uv, released_target=None):
    """Conservative text-only agreement. A lexical miss never excludes a sample."""
    steps = np.diff(xyz, axis=0)
    net = xyz[-1] - xyz[0]
    dist = float(np.linalg.norm(net))
    if dist < TEXT_ONLY["min_net_m"]:
        return None
    if released_target is not None:
        radial = np.linalg.norm(xyz-released_target, axis=1)
        progress = radial[-1]-radial[0]
        if progress >= TEXT_ONLY["min_net_m"] and progress >= TEXT_ONLY["progression"] * np.abs(np.diff(radial)).sum():
            return "withdraw"
    vertical = abs(net[2])
    horizontal = float(np.linalg.norm(net[:2]))
    if (vertical >= TEXT_ONLY["dominance"]*horizontal and
            vertical >= TEXT_ONLY["progression"]*np.abs(steps[:,2]).sum()):
        return "lift" if net[2] > 0 else "lower"
    screen = uv[-1]-uv[0]
    if (horizontal >= TEXT_ONLY["dominance"]*vertical and abs(screen[0]) >= TEXT_ONLY["min_screen_px"]
            and abs(screen[0]) >= TEXT_ONLY["dominance"]*abs(screen[1])
            and abs(screen[0]) >= TEXT_ONLY["progression"]*np.abs(np.diff(uv[:,0])).sum()):
        return "right" if screen[0] > 0 else "left"
    return None


def annotations(o, r, xyz, uv, actions, held, names, obj_positions, released_object):
    s,e = o["start"],o["end"]
    sign = np.sign(actions[s:e,6])
    closer = o["mode"]=="MOVE_CLOSED"
    obj = o["object_id"]
    if closer:
        verified = (o["terminal"]=="CLOSE" and obj in names and np.all(sign>0)
                    and bool(held[s:e+1,names.index(obj)].all()))
    else:
        verified = (o["mode"]=="MOVE_OPEN" and o["terminal"]=="OPEN" and obj is None
                    and np.all(sign<0) and not held[s:e+1].any())
    # The old verified release/withdrawal recording already separated release from this MOVE.
    target = obj_positions[s:e+1,names.index(released_object)] if released_object in names and not closer else None
    label = directional_label(xyz[s:e+1],uv[s:e+1],target) if verified else None
    text = PHRASES[label][int(closer)] if label else None
    if text and closer:
        text = text.format(object=object_phrase(obj,r["task"]))
    return label,text,bool(verified)


def extend(db, out):
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    allow = set(map(tuple,split("train")["experts"]))
    replay = {row["id"]:json.loads(row["record"]) for row in db.execute(
        "SELECT id,record FROM episode WHERE source='reverse'")}
    ix = Index(db,replay)
    labels=[]
    local_added=0
    for rid,r in replay.items():
        assert (r["task"],r["episode"]) in allow
        current = [dict(o) for o in db.execute("SELECT * FROM operation WHERE episode_id=? ORDER BY start,end,id",(rid,))]
        complete = [o for o in current if o["pool"]=="reverse_real"]
        assert len(complete)==1
        original=complete[0]
        proof=json.loads(original["provenance"])
        with h5py.File(r["path"],"r") as f:
            xyz,uv,actions,held,obj_positions = [f[k][:] for k in ("arm_xyz","arm_uv","actions","held","object_positions")]
            names=json.loads(f.attrs["names"])
            recorded_obj=str(f.attrs["object"])
            assert np.array_equal(f["frame_index"][:],np.arange(len(xyz))) and len(actions)==len(xyz)-1
            assert f.attrs["episode_train_source"]==r["episode"]
            assert f.attrs["observation_transition"]=="obs[t] -> actions[t] -> obs[t+1]"
        released=recorded_obj if proof.get("kind")=="R4" and original["start"]>0 else None
        seen={(o["start"],o["end"]) for o in current}
        # Older pilot records only had full-operation IDs. Fill missing scales from real positions.
        for size in SCALES:
            for s in range(original["start"],original["end"]-size+1):
                e=s+size
                if (s,e) in seen:
                    continue
                seen.add((s,e))
                oid=f"{rid}:reverse_{s}_{e}"
                ix.operation(oid,rid,"reverse_local",s,e,original["terminal"],original["mode"],
                             path_record(uv[s:e+1]),None,original["object_id"],
                             dict(parent_id=r["parent_physical_episode_id"],origin="real_replay_local"))
                ix.supervision(oid,list(range(s,e-15)),16,"ready")
                current.append(dict(db.execute("SELECT * FROM operation WHERE id=?",(oid,)).fetchone()))
                local_added+=1
        for o in current:
            label,text,agreed=annotations(o,r,xyz,uv,actions,held,names,obj_positions,released)
            oid=o["id"]
            if text:
                db.execute("UPDATE operation SET subtask=?,subtask_valid=1 WHERE id=?",(text,oid))
            ix.scope_ops[oid]=(rid,o["pool"],o["start"],o["end"],o["mode"],bool(o["path_valid"]),bool(text))
            # Use the same end-aligned guard as all existing 4/8/12-step supervision.
            for n in TAILS:
                t=o["end"]-n
                if t>=o["start"]:
                    ix.supervision(oid,[t],n,ENDPOINT_TAIL_STATUS)
            labels.append(dict(operation_id=oid,episode_id=rid,parent_episode=r["parent_physical_episode_id"],
                               task=r["task"],episode=r["episode"],start=o["start"],end=o["end"],
                               granularity="complete" if o["pool"]=="reverse_real" else "local",
                               mode=o["mode"],object_id=o["object_id"] or "",terminal_grip=o["terminal"],
                               observed_mode_agrees=agreed,lexical_class=label or "PATH_only",subtask=text or ""))
    for rid,t,n in sorted(ix.physical["reverse"]):
        if n<16:
            db.execute("INSERT INTO physical_window VALUES (?,?,?,0)",(rid,t,n))
        else:
            assert db.execute("SELECT 1 FROM physical_window WHERE episode_id=? AND t=? AND length=16",(rid,t)).fetchone()
    write_csv(out/"replay_annotation.csv",labels)
    counts=Counter((x["granularity"],x["mode"],x["lexical_class"]) for x in labels)
    write_csv(out/"replay_label_counts.csv",[dict(granularity=g,mode=m,label=l,operations=n)
                                               for (g,m,l),n in sorted(counts.items())])
    return labels,local_added


def check_loader(out):
    reader=InheritedWindows(out)
    checks=[]
    for granularity in ("reverse_real","reverse_local"):
        for n in (16,*TAILS):
            oid,t=reader.db.execute("""SELECT o.id,w.start FROM operation o
               JOIN window_span w ON w.operation_id=o.id WHERE o.pool=? AND w.length=? AND o.subtask_valid
               ORDER BY o.id,w.start LIMIT 1""",(granularity,n)).fetchone()
            a=reader.load(oid,t,n,"PATH")
            b=reader.load(oid,t,n,"SUBTASK")
            assert a["physical_key"]==b["physical_key"]
            assert a["condition"]["path"].shape==(32,6) and b["condition"]["path"] is None
            assert a["condition"]["subtask"] is None and b["condition"]["subtask"]
            assert np.array_equal(a["action"],b["action"]) and len(a["action"])==n
            assert all(len(x)==n+1 for x in a["views"])
            assert all(np.array_equal(x,y) for x,y in zip(a["views"],b["views"],strict=True))
            assert len(a["arm_masks"])==len(a["object_masks"])==n+1
            o=reader.db.execute("SELECT end FROM operation WHERE id=?",(oid,)).fetchone()
            if n<16:
                assert o["end"]==t+n
            checks.append(dict(operation=oid,physical_key=a["physical_key"],path_shape=[32,6],utterance=b["condition"]["subtask"],
                               rgb_frames=n+1,real_action_steps=n,end_aligned=(o["end"]==t+n)))
    reader.close()
    return checks


def build(parent,out):
    original=read(parent/"dataset_manifest.json")
    old=parent/"operations.sqlite"
    assert original["split"]=="Train" and digest(old)==original["sha256"]
    dest=out/"operations.sqlite"
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copyfile(old,dest)
    with sqlite3.connect(dest) as db:
        labels,added=extend(db,out)
        db.execute("ATTACH DATABASE ? AS frozen",(f"file:{old}?mode=ro",))
        assert not db.execute("""SELECT episode_id,t,length,historical FROM frozen.physical_window
            EXCEPT SELECT episode_id,t,length,historical FROM physical_window""").fetchone()
        assert not db.execute("""SELECT episode_id,t,length,historical FROM physical_window WHERE length=16
            EXCEPT SELECT episode_id,t,length,historical FROM frozen.physical_window""").fetchone()
        assert not db.execute("""SELECT id,episode_id,start,end,terminal,mode,object_id,path,path_valid,mode_valid
            FROM frozen.operation EXCEPT SELECT id,episode_id,start,end,terminal,mode,object_id,path,path_valid,mode_valid
            FROM operation""").fetchone()
        assert not db.execute("SELECT * FROM frozen.window_span EXCEPT SELECT * FROM window_span").fetchone()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert db.execute("PRAGMA quick_check").fetchone()[0]=="ok"
        totals=[dict(source=s,length=n,windows=c,historical=h) for s,n,c,h in db.execute("""
           SELECT e.source,p.length,count(*),sum(p.historical) FROM physical_window p JOIN episode e ON e.id=p.episode_id
           GROUP BY 1,2 ORDER BY 1,2""")]
        coverage=[dict(length=n,route=route,physical_windows=count) for n,route,count in db.execute("""
           WITH route_keys AS (
             SELECT DISTINCT w.episode_id,w.t,w.length,r.intent_type
               FROM physical_window w JOIN episode e ON e.id=w.episode_id
               JOIN window_span s ON s.episode_id=w.episode_id AND s.length=w.length AND w.t>=s.start AND w.t<s.stop
               JOIN condition_route r ON r.operation_id=s.operation_id WHERE e.source='reverse')
           SELECT length,intent_type,count(*) FROM route_keys GROUP BY 1,2 ORDER BY 1,2""")]
    write_csv(out/"replay_physical_coverage.csv",coverage)
    review=check_loader(out)
    (out/"loader_smoke.json").write_text(json.dumps(review,indent=2)+"\n")
    manifest=original|dict(format="v21-final-replay-annotations-v2",data=str(dest),sha256=digest(dest),
                  predecessor=str(parent/"dataset_manifest.json"),full_physical=totals,
                  replay_operations=len(labels),replay_local_operations_added=added,
                  replay_subtask_operations=sum(bool(o["subtask"]) for o in labels),
                  replay_observed_mode_mismatches=sum(not o["observed_mode_agrees"] for o in labels),
                  replay_route_coverage=coverage,lexical_only_checks=TEXT_ONLY,
                  annotation_script=str(Path(__file__).resolve()),replay_capture_added=0)
    (out/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    build(args.parent.resolve(),args.out.resolve())
