"""Stream completed HDF5s only. One writer per stable episode partition."""
from .reader import D,paths,uid,pixels

from robopilot import preencode as pre
import torch,sys,time,h5py
from concurrent.futures import ThreadPoolExecutor
def frames(p):
 return torch.from_numpy(pixels(p))
def run(rank,world):
 pre.ROOT=D/'cache'
 torch.set_num_threads(1)
 vae=pre.load_vae()
 print('ready',rank,torch.cuda.get_device_name())
 done=set();count=0
 with ThreadPoolExecutor(1) as pool:
  while True:
   end=True
   todo=[]
   for p in paths():
    if int(p.stem[7:])%world!=rank or p in done:continue
    if (pre.ROOT/(uid(p)+'.bf16')).exists():
     with h5py.File(p) as f:n=len(f['endpose/left_endpose'])
     if pre.complete(dict(episode_uid=uid(p),episode_length=n)):
      done.add(p);continue
    todo.append(p)
   if not todo:
    if end:break
    time.sleep(30);continue
   fut=pool.submit(frames,todo[0])
   for i,p in enumerate(todo):
    buf=fut.result()
    if i+1<len(todo):fut=pool.submit(frames,todo[i+1])
    z=pre.encode(vae,buf)
    pre.write(pre.ROOT/(uid(p)+'.bf16'),z)
    count+=len(z);done.add(p)
    print(len(done),uid(p),len(z),count)
 print('complete',rank,len(done),count)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
