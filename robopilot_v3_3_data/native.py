from common import *
from openwam.dataloader.robodojo import RoboDojoDataset,read_calibrated_eef20
from openwam.dataloader.utils.stats_computation.robodojo_stats_computation import build_and_save_robodojo_stats
stats=M/'robodojo_normalization_stats.npy'
tree=S/'native'
def reader(task,split='train'):
 return RoboDojoDataset(tree,task_name=task,normalization_stats_path=stats,normalization_stats_tasks=load(M/'source_manifest.json')['tasks'],unify_action_map=['0-9','34-43'],split=split)
if __name__=='__main__':
 allowed=set(load(M/'split_manifest.json')['train'])
 tasks=set()
 for r in episodes():
  if r['episode_uid'] not in allowed:continue
  p=Path(r['episode_path']);tasks.add(r['task_name'])
  link=tree/p.relative_to(H);link.parent.mkdir(parents=True,exist_ok=True)
  if not link.exists():link.symlink_to(p)
  assert link.resolve()==p.resolve()
 assert len(list(tree.glob('*/arx_x5/data/*.hdf5')))==len(allowed)
 if not stats.exists():build_and_save_robodojo_stats(dataset_dir=tree,output=stats,tasks=sorted(tasks),embodiment='arx_x5',variant='sim',action_mode='eef')
 ds=reader('stack_blocks');s=ds[0]
 assert ds._episode_files==reader('stack_blocks','val')._episode_files
 print('train=val native, explicit split required',len(ds),s['action'].shape,s['proprio'].shape,ds[len(ds)-1]['action_mask'].sum())
