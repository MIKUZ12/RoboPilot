"""Switch the validated V0 job to four local GPUs at a committed update."""

import argparse
import csv
import os
from pathlib import Path
import signal
import subprocess
import time

from handoff_wan_robomaster_v0_mlp import checkpoint, local_command
from idm_book_data import write_json
from wan_robomaster_v0_data import sha


def gpu_rows(fields,kind):
    text=subprocess.check_output(['nvidia-smi',f'--query-{kind}='+fields,'--format=csv,noheader'],text=True,timeout=20)
    return [[x.strip() for x in r] for r in csv.reader(text.splitlines())]


def idle_cards():
    used={r[0] for r in gpu_rows('gpu_uuid,pid','compute-apps') if len(r)==2}
    return [int(i) for i,u,n,m in gpu_rows('index,uuid,name,memory.used','gpu')
            if int(i)>=2 and 'H20' in n and u not in used and int(m.split()[0])<128]


def resume(out,pid):
    assert not any((out/p).exists() for p in ('mlp_handoff_intent.json','mlp_handoff.json','local_4h20_handoff.json'))
    deadline=time.monotonic()+2700
    while time.monotonic()<deadline:
        args=local_command(pid)
        assert b'torch.distributed.run' in args and str(out).encode() in args and b'train' in args
        c=checkpoint(out)
        if c is not None:
            cards=idle_cards()[:2]
            if len(cards)==2:break
        time.sleep(25)
    else:
        raise RuntimeError('A committed local checkpoint and two idle H20s were not simultaneously available.')
    previous,path=c
    assert previous>0
    report=dict(local_pid=pid,old_world=2,new_world=4,old_global_batch=16,new_global_batch=32,
                per_device_batch=8,physical_gpu_ids=[0,1,*cards],target='local_4gpu')
    write_json('local_4h20_switch_intent.json',dict(verified_checkpoint_step=previous,**report),out)
    os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        if not local_command(pid):break
        time.sleep(1)
    else:
        raise RuntimeError('The two-card process did not exit; the four-card job was not started.')
    number,path=checkpoint(out)
    assert number>=previous
    migration=out/'migration';migration.mkdir(exist_ok=True)
    keep=migration/f'fm_only_step_{number:04d}.pt'
    os.link(path,keep)
    checksum=sha(keep)
    assert set(cards)<=set(idle_cards()),'Target GPU was allocated during the checkpoint switch'
    write_json('local_4h20_handoff.json',dict(**report,resume_step=number,checkpoint=str(keep),checkpoint_sha256=checksum,
        local_two_gpu_stopped=True,checkpoint_contains_optimizer=True),out)
    print('Local 4-H20 continuation released from',number,'on',report['physical_gpu_ids'],flush=True)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(map(str,report['physical_gpu_ids']))}
    args=['bash','tests/run_wan_robomaster_v0_local4.sh',str(out)]
    os.execvpe('bash',args,env)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('local_torchrun_pid',type=int)
    a=p.parse_args();resume(a.out.resolve(),a.local_torchrun_pid)
