"""Direct, one-job TOS transfer. Only signed URLs for the exact files are supplied."""
import base64,concurrent.futures as ft,hashlib,json,math,os,shutil,tempfile,time,threading
from functools import lru_cache
from pathlib import Path
import requests
MODEL='mp_rank_00_model_states.pt'
PART=192<<20
RANGE=64<<20
_tls=threading.local()
@lru_cache(None)
def cfg():
    data=json.loads(Path(os.environ['RP_URL_FILE']).read_text())
    assert data['job']==os.environ['MLP_TASK_ID']
    return data
def uri(out=None):
    return cfg()['uri']
def request(method,url,ok=(200,),attempts=7,**kwargs):
    reason=''
    for n in range(attempts):
        if not hasattr(_tls,'session'):
            _tls.session=requests.Session()
            _tls.session.trust_env=False
        try:
            r=_tls.session.request(method,url,timeout=(12,240),allow_redirects=False,**kwargs)
            if r.status_code in ok:return r
            reason=str(r.status_code)
            if r.status_code in (403,404):break
        except Exception as ex:
            reason=type(ex).__name__
        if n<attempts-1:time.sleep(min(1.5**n,15))
    raise IOError('TOS '+method+' '+reason) from None
def ranged(url,offset,size,total):
    h={'Range':f'bytes={offset}-{offset+size-1}'}
    b=request('GET',url,ok=(206,),headers=h)
    assert b.headers['Content-Range']==f'bytes {offset}-{offset+size-1}/{total}'
    if len(b.content)!=size:raise IOError('Truncated range')
    return b.content
def readback(url,total,threads=4,target=None):
    """Read in order with bounded in-flight ranges. No second full copy in memory."""
    futures={};h=hashlib.sha256()
    with ft.ThreadPoolExecutor(threads) as pool:
        for pos in range(0,total,RANGE):
            for j in range(pos,min(total,pos+threads*RANGE),RANGE):
                if j not in futures:futures[j]=pool.submit(ranged,url,j,min(RANGE,total-j),total)
            b=futures.pop(pos).result()
            h.update(b)
            if target is not None:assert target.write(b)==len(b)
    return h.hexdigest()
def put_small(key,data):
    ref=cfg()['files'][key]
    request('PUT',ref['put'],data=data)
    if request('GET',ref['get']).content!=data:raise IOError('TOS small-object mismatch '+key)
def part(src,ref,i,n):
    with src.open('rb') as f:
        f.seek(i*PART)
        b=f.read(n)
    assert len(b)==n
    h={'Content-MD5':base64.b64encode(hashlib.md5(b).digest()).decode()}
    r=request('PUT',ref['put'][i],data=b,headers=h)
    return dict(PartNumber=i+1,ETag=r.headers['ETag'].strip('"'))
def publish_large(src,key):
    size=src.stat().st_size
    ref=cfg()['files'][key]
    num=math.ceil(size/PART)
    assert 0<num<=len(ref['put']),(key,size,num,len(ref['put']))
    threads=6 if size>9_000_000_000 else 2
    start=time.monotonic()
    h=hashlib.sha256()
    with ft.ThreadPoolExecutor(threads) as pool,src.open('rb') as f:
        tasks=[pool.submit(part,src,ref,i,min(PART,size-i*PART)) for i in range(num)]
        for b in iter(lambda:f.read(16<<20),b''):h.update(b)
        parts=[p.result() for p in tasks]
    digest=h.hexdigest()
    try:
        request('POST',ref['end'],json=dict(Parts=parts),attempts=3)
    except OSError:
        # Completion may have committed while the response was interrupted.
        ranged(ref['get'],0,1,size)
    if readback(ref['get'],size,threads)!=digest:raise IOError('TOS SHA256 mismatch '+key)
    record=dict(key=key,size=size,sha256=digest,parts=num,seconds=time.monotonic()-start,job=cfg()['job'])
    put_small(key+'.verified.json',json.dumps(record).encode())
    print('TOS verified',record,flush=True)
    return record
def publish(src,dest):
    key=str(dest).split('/tos_transfer/')[-1]
    if src.stat().st_size<5<<20:put_small(key,src.read_bytes())
    else:publish_large(src,key)
def save_tos(engine,root):
    import torch.distributed as dist
    rank=dist.get_rank()
    tag=f'step_{engine.global_steps:06d}'
    assert tag in cfg()['tags']
    dest=root/tag
    temp='/dev/shm' if shutil.disk_usage('/dev/shm').free>75*2**30 else '/tmp'
    with tempfile.TemporaryDirectory(dir=temp,prefix='rp37-') as scratch:
        stage=Path(scratch)
        (stage/tag).mkdir()
        engine.save_checkpoint(scratch,tag=tag,client_state={'completed_updates':engine.global_steps},save_latest=False)
        names=[f'bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt']
        if rank==0:
            names.append(MODEL)
            if tag==cfg()['tags'][0]:publish(stage/'zero_to_fp32.py',root/'zero_to_fp32.py')
        for name in names:publish(stage/tag/name,dest/name)
        dist.barrier()
        if rank==0:
            put_small('checkpoints/'+tag+'/latest',tag.encode())
            put_small('checkpoints/latest',tag.encode())
        dist.barrier()
    return tag
def metrics(out,step,final=False):
    put_small('metrics.jsonl',(out/'metrics.jsonl').read_bytes())
    if final:put_small('complete',(out/'complete').read_bytes())
    elif step in (40,110040):
        put_small('startup_passed',(out/'startup_passed').read_bytes())
        put_small('startup_measured',(out/'startup_measured').read_bytes())
def restore_cf():
    items=json.loads((Path(__file__).resolve().parent.parent/'cf37_recovery/input.json').read_text())
    tag=Path(os.environ['LOCAL_RESTORE'])/'step_110000'
    tag.mkdir(parents=True,exist_ok=False)
    size=sum(x['size'] for x in items.values())
    assert shutil.disk_usage(tag).free>size+6*2**30
    def get(x):
        name,row=x
        with (tag/name).open('wb') as f:
            digest=readback(cfg()['source'][name],row['size'],6 if name==MODEL else 3,f)
        if digest!=row['sha256']:raise IOError('Restore SHA256 mismatch '+name)
    t=time.monotonic()
    with ft.ThreadPoolExecutor(5) as pool:list(pool.map(get,items.items()))
    (tag.parent/'latest').write_text('step_110000')
    return dict(files=len(items),tag='step_110000',bytes=size,status='sha256-ok',seconds=time.monotonic()-t)
def stage():
    idx=os.environ['MLP_ROLE_INDEX']
    if cfg()['kind']=='rt':
        from rt37_cos10.stage import stage_node
        stage_node()
        p=Path(os.environ['RP_LOCAL'])/('decoded-'+idx+'.json')
        assert p.exists(),'local staging did not complete'
        put_small(p.name,p.read_bytes())
        proof=dict(files=2500,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    else:proof=restore_cf()
    proof.update(node=int(idx),job=cfg()['job'])
    print('STAGED',proof,flush=True)
    put_small('node-'+idx+'.json',json.dumps(proof).encode())
def report(status):
    idx=os.environ['MLP_ROLE_INDEX']
    raw=(Path(os.environ['RP_LOCAL'])/'node.log').read_bytes()[-256000:]
    keep=[line[:2048] for line in raw.splitlines() if b'X-Tos' not in line and b'http' not in line and b'RP_URL' not in line]
    put_small('node-'+idx+'.log',b'\n'.join(keep))
    put_small('exit-'+idx+'.json',json.dumps(dict(code=int(status),at=time.time())).encode())
if __name__=='__main__':
    import sys
    if sys.argv[1]=='stage':stage()
    elif sys.argv[1]=='report':report(sys.argv[2])
