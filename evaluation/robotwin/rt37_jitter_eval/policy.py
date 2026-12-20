"""One A800 policy process. Input is a clean public observation and the official instruction only."""
from rt37_jitter_eval.common import *
from rt37_jitter_eval.condition import Native,Plans,STATIC
from rt37_jitter_eval.kinematics import project,summarize
if TERRA:from tracking import Segmenter
from multiprocessing.connection import Listener
import os,time,sys,io,traceback,threading
from .rpc import slot
from .keypose import compile_program,describe
from concurrent.futures import ThreadPoolExecutor
gpu=threading.Lock()
import cv2,numpy as np,torch

D=Path(os.environ.get('D','/tmp/noqueue'))
I=os.environ.get('ROLE','0')
def request(out,case,idx,pub,receipt):
    inbox=D/I/'terra'
    inbox.mkdir(parents=True,exist_ok=True)
    plans=out/'plans'
    plans.mkdir(parents=True,exist_ok=True)
    frame=plans/f'{idx:03d}.jpg'
    ok=cv2.imwrite(str(frame),pub['images'][0][:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
    assert ok
    from .rpc import exchange
    answer=exchange(out,case,idx,receipt,frame,pub)
    assert (answer['case'],answer['chunk'])==(case,idx)
    assert answer['meta']['model']=='gpt-6.1-terra' and answer['meta']['effort']=='medium'
    return answer

def get_model(mode):
    if mode=='jointcheck':return None
    from robopilot.foundation import load_run
    path=TR/'robopilot.safetensors'
    weights=read(X/'protocol/weights.json')
    assert weights['size']==path.stat().st_size
    assert int((TR/'complete').read_text())==read(X/'protocol/train_plan.json')['updates']==42950
    assert (TR/'validated').read_text().strip()==weights['sha256']
    assert (X/'protocol/weights.json').is_file()
    print('loading',path,weights['sha256'],flush=True)
    return load_run(TR)

def plan_step(native,sam,model,out,case,meta,idx,pub,plans,prev):
    tic=time.monotonic()
    receipt=dict(jaws=describe(pub),last_executed=plans.last_executed,grippers=summarize(pub),active=plans.receipt(),executed_steps=idx*32,step_limit=meta['limit'])
    xyz,_=project(pub)
    if prev is not None:
        receipt.update(previous_route=prev[2],previous_subtask=prev[0],last_chunk_jaw_displacement_cm=((xyz-prev[1])*100).round(2).tolist())
    answer=request(out,case,idx,pub,receipt)
    if answer['guide'] is None:return dict(stop='PLANNER_ERROR'),np.zeros((0,16)),prev
    at=time.monotonic()
    route=answer['guide']['route']
    direct=None
    cond={}
    action=np.empty((0,0),dtype='f')
    base=case.split('/',1)[1]
    seed=int.from_bytes(hashlib.sha256(f'rt37-350-{base}-{idx}'.encode()).digest()[:4],'big')%(2**31)
    if route=='KEYPOSE':
        assert idx>0
        t=time.monotonic()
        moves,direct=compile_program(pub,answer['guide']['program'])
        plans.active={a:[] for a in ARMS}
        plans.issued={a:None for a in ARMS}
        active=plans.receipt()
        for a,xy in direct['projected'].items():
            if xy:active[a]=dict(issued=idx,entities=[dict(kind='DIRECT',points=xy)])
        tracking=dict(active=active,fallbacks={},refs={a:[] for a in ARMS})
        elapsed=0.
        seed=None
        control_s=time.monotonic()-t
    else:
        assert route=='WAM'
        with gpu:
            cond,tracking=plans.update(answer['guide'],pub,sam,idx)
            x=native.obs(pub,meta['instruction'])
            t=time.monotonic()
            with torch.inference_mode():
                output=model.generate(dict(**x,**cond),steps=20,seed=seed)
            for k in ('action','rgb_latents','future_sep'):
                if not output[k].isfinite().all():raise ValueError('non-finite '+k)
            assert output['future_sep'][...,32:,:].count_nonzero()==0
            action=output['action'][0].cpu().numpy()
            moves=native.action(action)
            elapsed=time.monotonic()-t
            control_s=elapsed
    assert moves.shape==(32,16) and np.isfinite(moves).all()
    flags=dict(chunk=idx,seed=seed,route=route,direct=direct,guide=answer['guide'],planner=answer['meta'],**tracking,
               planner_wall_s=at-tic,input_s=t-at,wam_s=elapsed,control_s=control_s,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    state={k:v for k,v in pub.items() if k!='images'}
    image=np.stack(pub['images'])
    # Keep reference masks losslessly at native resolution. The training tensors are reproducible.
    np.savez_compressed(out/'plans'/f'{idx:03d}.npz',**state,images=image,action=action,command=moves,
                        **{k:v.numpy() for k,v in cond.items()})
    write(out/'plans'/f'{idx:03d}.issued.json',flags)
    print(case,idx,round(flags['planner_wall_s'],2),round(elapsed,2),flags['refs'],tracking['fallbacks'],flush=True)
    return flags,moves,(answer['guide']['subtask'],xyz,route)

def main(mode):
    assert 'A800' in torch.cuda.get_device_name(0)
    native=Native()
    model=get_model(mode)
    sam=Segmenter(torch.device('cuda:0')) if TERRA else None
    print('ready',flush=True)
    n=int(os.environ['N_LANES'])
    with ThreadPoolExecutor(n) as pool:
        workers=[pool.submit(serve,os.environ['JOBNAME']+'-'+str(i),os.environ['TMPBASE']+'/s'+str(i)+'.sock',native,sam,model) for i in range(n)]
        for worker in workers:worker.result()
def serve(lane,socket,native,sam,model):
    try:
        slot.lane=lane
        serve_loop(socket,native,sam,model)
    except Exception:
        traceback.print_exc()
        Path(socket+'.error').touch()
        raise
def serve_loop(socket,native,sam,model):
    with Listener(socket,family='AF_UNIX') as listener:
        while True:
            with listener.accept() as c:
                case=c.recv_bytes().decode()
                if case=='shutdown':break
                meta=json.loads(case);case=meta.pop("case")
                plans,prev=Plans(),None
                out=X/'episodes'/case
                out.mkdir(parents=True,exist_ok=True)
                idx=0
                while True:
                    data=c.recv_bytes()
                    if data==b'end':break
                    with np.load(io.BytesIO(data),allow_pickle=False) as z:
                        pub=dict(z)
                    plans.last_executed=json.loads(pub.pop('last_executed').item())
                    assert sorted(pub)==['E','K','images','state']
                    flags,moves,prev=plan_step(native,sam,model,out,case,meta,idx,pub,plans,prev)
                    c.send_bytes(json.dumps(dict(**flags,command=moves.tolist()),allow_nan=False).encode())
                    idx+=1
if __name__=='__main__':main(sys.argv[1])
