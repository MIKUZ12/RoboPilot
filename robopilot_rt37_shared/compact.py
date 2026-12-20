"""Make only the hot tensors local to the vePFS-only training nodes."""
from .reader import D,MAN,episodes,reader
from openwam.dataloader.robotwin import map_to_unify,UNIFY_DIM
from concurrent.futures import ThreadPoolExecutor
import numpy as np,h5py,json,os,hashlib,shutil
from pathlib import Path
from common import save
def state(ep):
 u=ep['episode_uid'];r,_=reader(ep['task_name'],True)
 with h5py.File(ep['episode_path']) as f:
  a=r._read_raw_actions(f,0,ep['episode_length'])
 raw=r._normalizer.normalize(a)
 mapped,mask=map_to_unify(raw.astype(np.float32),r._unify_dst_index,UNIFY_DIM)
 assert np.isfinite(mapped).all() and mask.sum()==20
 with (D/'states'/(u+'.tmp')).open('wb') as f:np.save(f,mapped)
 (D/'states'/(u+'.tmp')).replace(D/'states'/(u+'.npy'))
 prompts=json.loads(Path(ep['instruction_file']).read_text())['seen']
 save(D/'states'/(u+'.json'),prompts)
def states():
 (D/'states').mkdir(exist_ok=True)
 rows=episodes()
 for name in sorted({r['task_name'] for r in rows}):
  reader(name,True)
  with ThreadPoolExecutor(6) as ex:list(ex.map(state,[r for r in rows if r['task_name']==name]))
if __name__=="__main__":states()
