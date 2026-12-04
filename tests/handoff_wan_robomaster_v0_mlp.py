"""Transfer this V0 run from the local torchrun to the admitted MLP worker."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import torch

from idm_book_data import write_json
from wan_robomaster_v0_data import read, sha


def local_command(pid):
    path=Path(f'/proc/{pid}/cmdline')
    return path.read_bytes().split(b'\0') if path.is_file() else []


def running_remote(job):
    result=subprocess.run(['/root/.volc/bin/mlp','ml_task','list','--name',job,'--status','Running',
                            '--format','Id,Status','--limit','6','-o','json'],
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=30)
    raw=result.stdout
    if result.returncode:return False
    decoder=json.JSONDecoder()
    for i,c in enumerate(raw):
        if c not in '{[':continue
        try:
            result,_=decoder.raw_decode(raw[i:])
        except json.JSONDecodeError:
            continue
        pending=[result]
        while pending:
            node=pending.pop()
            if isinstance(node,dict):
                if node.get('Id')==job and str(node.get('Status','')).lower()=='running':return True
                pending.extend(node.values())
            elif isinstance(node,list):pending.extend(node)
    return False


def checkpoint(out):
    def step(file):
        saved=torch.load(file,map_location='cpu',weights_only=True)
        assert saved['objective']=='video_fm_only' and saved['optimizer']['state']
        return int(saved['step'])
    snapshots=[(int(p.stem.split('_')[-1]),p) for p in out.glob('checkpoint_*.pt')]
    resume=out/'resume.pt'
    if resume.exists():snapshots.append((step(resume),resume))
    if not snapshots:return None
    number,path=max(snapshots)
    assert step(path)==number
    return number,path


def transfer(out,pid,job):
    pending=out/'mlp_ready.json'
    handoff=out/'mlp_handoff.json'
    assert not handoff.exists()
    deadline=time.monotonic()+6*3600
    while time.monotonic()<deadline:
        args=local_command(pid)
        if not args:raise RuntimeError('The local V0 runner ended before handoff; no remote training was released.')
        assert b'torch.distributed.run' in args and str(out).encode() in args and b'train' in args
        if pending.is_file():
            remote=read(pending)
            assert remote['ready'] and remote['world']==4 and remote['global_batch']==32 and remote['optimizer_updates']==0
            if checkpoint(out) and running_remote(job):
                break
        time.sleep(30)
    else:
        raise RuntimeError('Timed out waiting for a verified MLP worker and an atomic local checkpoint.')
    candidate=checkpoint(out)
    assert candidate is not None
    write_json('mlp_handoff_intent.json',dict(local_pid=pid,job_id=job,local_checkpoint=str(candidate[1]),
               verified_checkpoint_step=candidate[0],authorized_global_batch=32),out)
    os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        if not local_command(pid):break
        time.sleep(1)
    else:
        raise RuntimeError('Local torchrun did not exit; the MLP worker was not released.')
    number,path=checkpoint(out)
    migration=out/'migration';migration.mkdir(exist_ok=True)
    saved=migration/f'fm_only_step_{number:04d}.pt'
    os.link(path,saved)
    write_json('mlp_handoff.json',dict(resume_step=number,checkpoint=str(saved),checkpoint_sha256=sha(saved),
        job_id=job,old_world=2,new_world=4,old_global_batch=16,new_global_batch=32,per_device_batch=8,
        local_pid=pid,local_stopped=True,checkpoint_contains_optimizer=True,criterion='engineering readiness'),out)
    print('Protected V0 handoff released at step',number,'to',job,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('pid',type=int);p.add_argument('job')
    a=p.parse_args();transfer(a.out.resolve(),a.pid,a.job)
