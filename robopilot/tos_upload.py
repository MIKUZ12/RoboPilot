"""Run on the project dev host. Credentials and large staging files stay local."""
import concurrent.futures as futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from .tos_checkpoint import BLOCK, MODEL, atomic, uri

job=sys.argv[1]
assert re.fullmatch('t-[0-9]{14}-[a-z0-9]+',job)
run=Path(__file__).resolve().parents[1]/'runs'/job/'train'
base=run/'tos_transfer'
url=uri(run)
shards=[f'bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt' for i in range(24)]
slots=threading.Semaphore(4)
env={k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy')}

def tos(*args):
    p=subprocess.run(['/usr/bin/tosutil',*args],env=env,capture_output=True,text=True,timeout=900)
    if p.returncode and args[0]=='rm' and ('AccessDenied' in p.stdout or 'status [403]' in p.stdout):
        raise PermissionError('ToS rejected DeleteObject on '+args[1])
    if p.returncode:
        raise IOError(f'ToS {args[0]} {p.returncode} {p.stdout[-270:]}')
    return p.stdout

def upload(d):
    key=d.relative_to(base).as_posix()
    if not (key in ('run.json','robopilot.safetensors','checkpoints/zero_to_fp32.py') or
            re.fullmatch('checkpoints/step_[0-9]{6}',str(d.parent.relative_to(base))) and
            d.name in shards+[MODEL,'latest']):
        raise ValueError(key)
    remote=url+'/'+('checkpoints/latest' if d.name=='latest' else key)
    req=json.loads((d/'request').read_text())
    size=req['size']
    if not 0<size<50*2**30:raise ValueError(size)
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='rp37-upload-') as temp:
        src=Path(temp)/d.name
        h=hashlib.sha256()
        with src.open('wb') as f:
            idx=0
            atomic(d/'want',b'0')
            start=time.monotonic()
            while f.tell()<size:
                if time.monotonic()-start>1200:raise TimeoutError(key)
                try:chunk=(d/'block').read_bytes()
                except FileNotFoundError:
                    time.sleep(.025)
                    continue
                if int.from_bytes(chunk[:8],'big')==idx:
                    view=memoryview(chunk)[8:]
                    h.update(view)
                    f.write(view)
                    idx+=1
                    atomic(d/'want',str(idx if f.tell()<size else -1).encode())
                (d/'block').unlink()
        digest=h.hexdigest()
        if src.stat().st_size!=size or digest!=req['sha256']:raise IOError('Transfer mismatch '+key)
        if d.name.endswith('.pt') and not zipfile.is_zipfile(src):raise IOError('Bad zip '+key)
        if d.name=='latest':
            if src.read_text()!=d.parent.name or not all((d.parent/n/'verified').exists() for n in [MODEL]+shards):
                raise ValueError('Incomplete '+key)
        with slots:
            tos('cp',str(src),remote,'-p=6','-vchecksum','-meta=sha256:'+digest,'-cpd='+temp)
            info=tos('stat',remote,'-sbh')
            if not re.search(r'(?m)^Size:\s+'+str(size)+r'\s*$',info) or 'sha256='+digest not in info:
                raise IOError('Bad ToS stat '+key)
            # Read from the bucket, independent of CloudFS metadata and its cache.
            check=Path(temp)/'readback'
            tos('cp',remote,str(check),'-f','-p=6','-vchecksum','-cpd='+temp)
            with check.open('rb') as f:
                r=hashlib.sha256()
                for b in iter(lambda:f.read(BLOCK),b''):r.update(b)
                if r.hexdigest()!=digest:raise IOError('Readback mismatch '+key)
        print(time.ctime(),'verified',key,size,flush=True)
        atomic(d/'verified',digest.encode())

def rotate():
    root=base/'checkpoints'
    tags=sorted(p.parent.parent.name for p in root.glob('step_*/latest/verified') if re.fullmatch('step_[0-9]{6}',p.parent.parent.name))
    if not tags:return
    # A resumed run can also inherit the previous model without its optimizer.
    models=sorted(set(tags) | {p.parent.name for p in root.glob('step_*/model_only')
        if re.fullmatch('step_[0-9]{6}',p.parent.name) and (p.parent/MODEL/'verified').is_file()
        and p.parent.name < tags[-1]})
    pending=[(t,name) for t in models[:-1]
             for name in (shards if t in tags else [])+([MODEL] if t not in models[-2:] else [])
             if not (root/t/name/'retired').exists()]
    denied=run/'tos_delete_denied'
    for t,name in pending:
        if denied.exists():break
        p=root/t/name
        remote=url+'/checkpoints/'+t+'/'+name
        if 'sha256='+(p/'verified').read_text() not in tos('stat',remote,'-sbh'):
            raise IOError('Unexpected ToS object '+remote)
        try:
            tos('rm',remote,'-f')
        except PermissionError as err:
            atomic(denied,str(err).encode())
            print(time.ctime(),err,flush=True)
            break
        (p/'retired').touch()
        print('retired',remote,flush=True)
    remaining=[t+'/'+n for t,n in pending if not (root/t/n/'retired').exists()]
    status=dict(root=url+'/checkpoints',latest=tags[-1],
                models=[t for t in models if not (root/t/MODEL/'retired').exists()],
                optimizer=tags[-1],optimizer_shards={t:sum(not (root/t/n/'retired').exists() for n in shards)
                                                  for t in tags},
                target_models=models[-2:],target_optimizer=tags[-1],
                pending_delete=remaining,delete_blocked=denied.exists())
    atomic(run/'retention.json',json.dumps(status,indent=2).encode())

def serve():
    run.parent.mkdir(exist_ok=True)
    with (run.parent/'upload.lock').open('a') as lock, futures.ThreadPoolExecutor(26) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active={}
        rotated=None
        while True:
            for d,f in list(active.items()):
                if f.done():
                    del active[d]
                    try:f.result()
                    except Exception:
                        traceback.print_exc()
                        time.sleep(2)
            if (base/'robopilot.safetensors/verified').exists():return
            if list(run.parent.glob('failed-*')) and not active:return
            tags=sorted(base.glob('checkpoints/step_*/latest/verified'))
            latest = (tags[-1], len(list(base.glob('checkpoints/step_*/model_only')))) if tags else None
            retry=run/'retry_retention'
            if retry.exists():
                retry.unlink()
                (run/'tos_delete_denied').unlink(missing_ok=True)
                rotated=None
            if latest and rotated!=latest:
                try:
                    rotate()
                    rotated=latest
                except Exception:traceback.print_exc()
            for p in base.glob('**/request'):
                d=p.parent
                if d not in active and not (d/'verified').exists():active[d]=pool.submit(upload,d)
            time.sleep(1 if active else 5)
if __name__=='__main__':serve()
