from .reader import D,ROOT,MAN,STATS,paths,uid,CAMS
from common import writepq,save
from openwam.dataloader.utils.stats_computation.robotwin_stats_computation import compute_multitask_robotwin_stats,atomic_save_stats_npy
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import h5py,numpy as np,json,hashlib
def summarize(p):
 instr=p.parent.parent/'instructions'/(p.stem+'.json')
 text=json.loads(instr.read_text())['seen']
 assert len(text)>0 and all(x.strip() for x in text),instr
 with h5py.File(p,'r') as f:
  n=len(f['endpose/left_endpose'])
  assert n>=2
  for c in CAMS:
   assert len(f['observation/'+c+'/rgb'])==n
  for a in ('left','right'):
   x=f['endpose/'+a+'_endpose'][:]
   g=f['endpose/'+a+'_gripper'][:]
   assert x.shape==(n,7) and g.shape==(n,) and np.isfinite(x).all() and np.isfinite(g).all()
   assert np.max(abs(np.linalg.norm(x[:,3:],axis=1)-1))<.001,p
  assert f['observation/head_camera/extrinsic_cv'].shape==(n,3,4)
 return dict(task_name=p.parents[3].name,episode_path=str(p),episode_uid=uid(p),
             episode_length=n,instruction_file=str(instr),seen=len(text),
             sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)
def main():
 files=paths()
 tasks=sorted({p.parents[3].name for p in files})
 assert len(tasks)==50 and len(files)==2500,(len(tasks),len(files))
 assert set(files)=={ROOT/t/'aloha-agilex_clean_50/aloha-agilex_clean_50/data'/f'episode{i}.hdf5' for t in tasks for i in range(50)}
 with ThreadPoolExecutor(8) as ex:rows=list(ex.map(summarize,files))
 assert len({x['sha256'] for x in rows})==2500
 save(D/'reports/integrity.json',dict(verified=len(rows),bytes=sum(x['bytes'] for x in rows),algorithm='SHA256-local'))
 native=D/'native'
 for t in tasks:
  d=native/t/'aloha-agilex_clean_50'
  d.parent.mkdir(exist_ok=True,parents=True)
  src=ROOT/t/d.name/d.name
  if not d.is_symlink():d.symlink_to(src,target_is_directory=True)
  assert d.resolve()==src
 stats=compute_multitask_robotwin_stats(str(native),'aloha-agilex','clean_50',tasks=tasks)
 assert stats['num_timesteps']==sum(x['episode_length'] for x in rows)
 atomic_save_stats_npy(str(STATS),stats)
 writepq(MAN/'episodes.parquet',rows)
 save(MAN/'split_manifest.json',dict(train=[x['episode_uid'] for x in rows],val=[]))
 save(MAN/'source_manifest.json',dict(repository='shared/robotwin2.0/dataset-unzip/aloha-agilex_clean_50',directory=str(ROOT),tasks=tasks,
     episodes=len(rows),frames=stats['num_timesteps'],normalization=str(STATS),hdf5_bytes=sum(x['bytes'] for x in rows)))
 print('source complete',stats['num_timesteps'])
if __name__=='__main__':main()
