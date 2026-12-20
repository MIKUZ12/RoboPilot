"""Stage an unchanged Clean HDF5 copy for workers with project-only mounts.
Each worker decodes RGB once to private node-local memory. No jittered observations are cached."""
import concurrent.futures as ft
import time, os, json, hashlib,sys,shutil,errno
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
J=Path(__file__).resolve().parent
W=Path(os.getenv('RP_RT_DATA', str(J.parents[2]/'robopilot_rt37_shared')))
R=J/'reports'
HDF=Path(os.getenv('RP_RT_HDF',str(J.parents[2]/'rt37_jitter128/rgb')))
HW=(384,320,3)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def samples():
    entries=pq.read_table(W/'manifests/episodes.parquet').to_pylist()
    assert len(entries)==2500 and len({r['sha256'] for r in entries})==2500
    return sorted(entries,key=lambda r:(-r['episode_length'],r['episode_uid']))
def copy(row):
    p=Path(row['episode_path'])
    dest=HDF/(row['episode_uid']+'.hdf5')
    if dest.is_file() and dest.stat().st_size==row['bytes'] and sha(dest.read_bytes())==row['sha256']:return row['bytes']
    data=p.read_bytes()
    assert len(data)==row['bytes'] and sha(data)==row['sha256'],str(p)
    tmp=dest.with_suffix('.tmp')
    for retry in range(70):
        try:
            tmp.write_bytes(data)
            tmp.replace(dest)
            return len(data)
        except OSError as e:
            if e.errno not in (errno.EDQUOT,errno.ENOSPC) or retry==69:raise
            tmp.unlink(missing_ok=True)
            time.sleep(4)
def prepare():
    HDF.mkdir(parents=True,exist_ok=True)
    R.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    with ft.ThreadPoolExecutor(6) as pool:
        n=sum(pool.map(copy,samples()))
    assert n==35044845222
    (R/'staged.json').write_text(json.dumps(dict(bytes=n,seconds=time.monotonic()-t,count=2500,algorithm='sha256')))
    print('HDF staged',n)
def worker_init():
    import cv2
    cv2.setNumThreads(1)
def decode(row):
    from robopilot_rt37_shared.reader import pixels
    uid=row['episode_uid']
    p=HDF/(uid+'.hdf5')
    assert sha(p.read_bytes())==row['sha256'],p
    v=pixels(p)
    assert v.shape==(row['episode_length'],*HW) and v.dtype==np.uint8
    dest=Path(os.environ['JITTER_RGB'])/(uid+'.rgb')
    tmp=dest.with_suffix('.part')
    v.tofile(tmp)
    assert v.nbytes==tmp.stat().st_size
    tmp.replace(dest)
    return uid,dict(frames=len(v),sha256=sha(v))
def stage_node():
    from robopilot_rt37_shared.reader import pixels
    worker_init()
    root=Path(os.environ['JITTER_RGB'])
    root.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    size=shutil.disk_usage(root).free
    print('Worker staging memory',size,root,flush=True)
    if size<230*10**9:
        # Read the same raw RGB windows from HDF5 in the loader if tmpfs is small.
        (root/'direct').touch()
        print('Limited tmpfs, using staged HDF5 directly',flush=True)
        return
    index={}
    with ft.ProcessPoolExecutor(24,initializer=worker_init) as pool:
        for uid,stat in pool.map(decode,samples()):
            index[uid]=stat
    assert len(index)==2500 and sum(r['frames'] for r in index.values())==552287
    meta=json.dumps(index,sort_keys=True).encode()
    log=Path(os.environ['RP_LOCAL'])/('decoded-'+os.environ['MLP_ROLE_INDEX']+'.json')
    tmp=log.with_suffix('.tmp')
    tmp.write_bytes(meta);tmp.replace(log)
    print('Decoded',len(index),time.monotonic()-t,sha(meta),flush=True)
if __name__=='__main__':
    {'copy':prepare,'worker':stage_node}[sys.argv[1]]()
