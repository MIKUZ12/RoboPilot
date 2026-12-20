"""Memory and timing on true cached RoboTwin rows, no update."""
from . import reader
from .reader import D,ROOT
from .data import sample,side
from .index import one
from openwam.dataloader.utils.stats_computation.robotwin_stats_computation import compute_normalization_stats,atomic_save_stats_npy
from robopilot.foundation import load_native
from robopilot.model import RoboPilot
import random,numpy as np,torch,time,statistics,yaml,json
def main():
 torch.manual_seed(350);random.seed(350)
 task='adjust_bottle'
 reader.STATS=D/'reports/probe_stats.npy'
 stats=compute_normalization_stats(str(ROOT/task/'aloha-agilex_clean_50/aloha-agilex_clean_50/data'))
 atomic_save_stats_npy(str(reader.STATS),stats)
 rows=[]
 for i in range(4):
  uid=f'{task}__episode{i}'
  a,seq=side(uid)
  tab,_,_=one(dict(task_name=task,episode_uid=uid,episode_length=a.n))
  for j in [1,25,55,75,93,108]:
   row=tab.slice(j,1).to_pylist()[0]
   rows.append(sample(row,True))
 cfg=yaml.safe_load((D.parent/'robopilot/sep_v37.yaml').read_text())
 native=load_native(cfg['foundation']+'/checkpoint_step_154000.safetensors')
 m=RoboPilot(native,**cfg['model']).train()
 print('parameters',sum(p.numel() for p in m.parameters() if p.requires_grad))
 out=[]
 for batch in [16,32,48,64]:
  try:
   torch.cuda.reset_peak_memory_stats()
   secs=[]
   for rep in range(3):
    torch.cuda.synchronize();start=time.perf_counter()
    loss=m([rows[(j+rep)%len(rows)] for j in range(batch)])['loss']
    loss.backward()
    assert loss.isfinite().item()
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize();secs.append(time.perf_counter()-start)
   sec=statistics.median(secs[1:])
   a=dict(device=torch.cuda.get_device_name(),batch=batch,seconds=sec,rows_s=batch/sec,peak_gib=torch.cuda.max_memory_allocated()/2**30,reserved_gib=torch.cuda.max_memory_reserved()/2**30)
   print(a);out.append(a)
   (D/'reports/batch_probe.json').write_text(json.dumps(out,indent=2))
   if a['peak_gib']>72:break
  except torch.cuda.OutOfMemoryError:
   print('oom',batch);break
if __name__=='__main__':main()
