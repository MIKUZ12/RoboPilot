"""Join disjoint Volcengine Val shards and reuse completed local episodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from diagnose_b1_place import read
from idm_book_data import write_json
from run_libero10_val import CHECKPOINTS, cases, route_path, select_zero


def paths(root,task):
    return [route_path(root,step,c,"tracked") for c in cases(root) if c["task"]==task for step in CHECKPOINTS]


def complete(folders):
    return all((p/"metrics.json").is_file() for p in folders)


def running(pid,root):
    try:
        cmd=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return str(root).encode() in cmd and b"tests/run_libero10_val.py" in cmd


def task_status(task_id):
    p=subprocess.run(["volc","ml_task","list","--name",task_id,"--status","Queue,Staging,Running,Success,Failed,Killed",
                      "--limit","2","--output","json","--format","Id,Status,ExitCode"],
                     capture_output=True,text=True,timeout=30)
    if p.returncode==0:
        for line in reversed(p.stdout.splitlines()):
            if line.startswith("[{"):
                return next((row["Status"] for row in json.loads(line) if row["Id"]==task_id),None)
    return None


def import_completed(source,destination):
    for old,new in zip(source,destination,strict=True):
        if (new/"metrics.json").exists() or not (old/"metrics.json").exists():
            continue
        row=read(old/"metrics.json")
        assert old.name==new.name and old.parent.name==new.parent.name
        new.mkdir(parents=True,exist_ok=True)
        for asset in old.iterdir():
            if asset.is_file() and asset.name!="metrics.json":
                shutil.copy2(asset,new/asset.name)
        row["panel"]=str(new/Path(row["panel"]).name)
        row["cloud_source"]=str(old)
        write_json("metrics.json",row,new)


def gpu(root,card,args,log):
    env={**os.environ,"CUDA_VISIBLE_DEVICES":str(card),"MUJOCO_EGL_DEVICE_ID":str(card)}
    with (root/log).open("ab") as stream:
        subprocess.run(["bash","tests/run_vta_tracks.sh","tests/run_libero10_val.py",str(root),*args],
                       check=True,env=env,stdout=stream,stderr=subprocess.STDOUT)


def transfer(root,cloud,spec):
    initial,tail,card,pid,job=(spec[k] for k in ("initial","tail","card","pid","job"))
    first=paths(root,initial)
    dest=paths(root,tail)
    src=paths(cloud,tail)
    while running(pid,root):
        if complete(first):
            os.kill(pid,signal.SIGTERM)
            break
        time.sleep(12)
    while running(pid,root):
        time.sleep(5)
    if not complete(first):
        gpu(root,card,["full","--tasks",str(initial)],f"resume_task{initial}.log")
    deadline=time.monotonic()+9000
    while True:
        import_completed(src,dest)
        if complete(dest):
            break
        try:
            status=task_status(job)
        except subprocess.TimeoutExpired:
            status=None
        if status in ("Failed","Killed","Success") or time.monotonic()>deadline:
            print("CLOUD_HANDOFF_FALLBACK",tail,job,status,flush=True)
            gpu(root,card,["full","--tasks",str(tail)],f"resume_task{tail}.log")
            break
        time.sleep(150)
    assert complete(dest)
    print("TASK_DONE",initial,tail,job,flush=True)


def main(root,cloud,plan):
    with ThreadPoolExecutor(max_workers=len(plan)) as pool:
        for future in [pool.submit(transfer,root,cloud,p) for p in plan]:
            future.result()
    completed_transfers={t for row in plan for t in (row["initial"],row["tail"])}
    # The original parallel launcher remains responsible for local-only
    # shards and Task 0. A terminated cloud handoff is expected there.
    cutoff=time.monotonic()+10800
    while not all(complete(paths(root,t)) for t in range(10) if t not in completed_transfers):
        if time.monotonic()>cutoff:
            raise TimeoutError("Local-only shards did not finish")
        time.sleep(30)
    (root/"full_done").touch()
    chosen=select_zero(root)
    cards=(2,3,5,6,7)
    if chosen:
        with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
            for f in [pool.submit(gpu,root,cards[i],
                       ["zero","--worker",str(i),"--world",str(len(chosen))],f"zero_gpu{cards[i]}.log")
                      for i in range(len(chosen))]:
                f.result()
    (root/"zero_done").touch()
    subprocess.run(["bash","tests/run_vta_tracks.sh","tests/report_libero10_val.py",str(root)],check=True)
    archive=Path((root/"archive_path").read_text().strip())
    shutil.copytree(root,archive,dirs_exist_ok=True,symlinks=True)
    print("ARCHIVED",archive,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("cloud",type=Path)
    parser.add_argument("plan",type=Path)
    args=parser.parse_args()
    main(args.root,args.cloud,read(args.plan))
