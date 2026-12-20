"""Encode each native TI2V window independently, decoding each source frame once."""
import argparse, json, os, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np
import torch
import yaml
from safetensors import safe_open
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38
from openwam.model.video_backbone.wan.encode import encode_video
from dataset37 import MAN, task_reader
from .vae_cache import ROOT, RECORD_BYTES, SHAPE, BATCH
import pyarrow.parquet as pq

def load_vae():
    foundation = yaml.safe_load(Path(__file__).with_name('sep_v37.yaml').read_text())['foundation']
    vae = WanVideoVAE38().eval()
    prefix = 'video_backbone.vae.'
    with safe_open(str(Path(foundation)/'checkpoint_step_154000.safetensors'), framework='pt') as f:
        vae.load_state_dict({k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    return vae.to('cuda', torch.bfloat16).requires_grad_(False)

def episodes():
    rows = pq.read_table(MAN/'episodes.parquet',columns=['episode_uid','task_name','episode_length']).to_pylist()
    return sorted(rows,key=lambda x:x['episode_uid'])

def pixels(row):
    reader, ids = task_reader(row['task_name'])
    index = ids[row['episode_uid'].split('__')[-1]]
    n = row['episode_length']
    assert reader._episode_lengths[index] == n and reader._color_jitter is None
    assert reader._video_sample_indices == list(range(0,33,4))
    buf = np.empty((n,384,320,3),np.uint8)
    with h5py.File(reader._episode_files[index],'r') as f:
        for i in range(n):
            buf[i] = np.asarray(reader._video_at(f,i))
    return torch.from_numpy(buf)

@torch.no_grad()
def encode(vae, frames, starts=None):
    frames = frames.to('cuda')
    n = len(frames)-1
    if starts is None:
        starts = torch.arange(n,device='cuda')
    else:
        starts = torch.as_tensor(starts,device='cuda')
    # Repeat exactly the last observation at the episode tail. Reset temporal
    # context on every window, including windows separated by only one tick.
    indices = (starts[:,None]+torch.arange(0,33,4,device='cuda')).clamp_max(n)
    if len(indices)%BATCH:
        indices = torch.cat([indices,indices[-1:].expand(BATCH-len(indices)%BATCH,-1)])
    chunks=[]
    for ix in indices.split(BATCH):
        video = frames[ix].to(torch.bfloat16)
        video = (video*(2/255)-1).permute(0,4,1,2,3).contiguous()
        chunks.append(encode_video(video,vae=vae).to(torch.bfloat16))
    out=torch.cat(chunks)[:len(starts)].contiguous()
    assert out.shape==(len(starts),*SHAPE) and torch.isfinite(out).all()
    return out.cpu()

def write(path,z):
    tmp=path.with_suffix(f'.tmp.{os.getpid()}')
    z.view(torch.uint16).numpy().tofile(tmp)
    if tmp.stat().st_size != len(z)*RECORD_BYTES:
        raise IOError(str(tmp))
    tmp.replace(path)

def complete(row):
    f=ROOT/(row['episode_uid']+'.bf16')
    return f.is_file() and f.stat().st_size==(row['episode_length']-1)*RECORD_BYTES

def balance(todo,world):
    # Spread long demonstrations over devices.
    bins=[[] for _ in range(world)]
    sizes=[0]*world
    for row in sorted(todo,key=lambda r:-r['episode_length']):
        i=min(range(world),key=sizes.__getitem__)
        bins[i].append(row)
        sizes[i]+=row['episode_length']-1
    return bins

def run(rank,world,pilot):
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    todo=episodes()
    if pilot:
        todo=[r for r in todo if r['episode_uid'] in [t+'__episode_0000000' for t in ('fill_pen_holder','fold_clothes','cover_blocks','deposit_coin')]]
    todo=[r for r in balance(todo,world)[rank] if not complete(r)]
    if not todo:return
    vae=load_vae()
    start=time.perf_counter()
    print('start',rank,len(todo),torch.cuda.get_device_name(),flush=True)
    count=0
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(pixels,todo[0])
        for j,row in enumerate(todo):
            x=future.result()
            if j+1<len(todo):future=pool.submit(pixels,todo[j+1])
            z=encode(vae,x)
            write(ROOT/(row['episode_uid']+'.bf16'),z)
            count+=len(z)
            if pilot or j%10==0 or j+1==len(todo):
                print(json.dumps(dict(rank=rank,episodes=j+1,uid=row['episode_uid'],windows=count,
                                      seconds=time.perf_counter()-start)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=1)
    args=p.parse_args()
    run(args.rank,args.world,args.pilot)
