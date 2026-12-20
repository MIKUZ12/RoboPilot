from pathlib import Path
from functools import lru_cache
from openwam.dataloader.robotwin import RoboTwinDataset
import h5py,numpy as np
D=Path(__file__).resolve().parent
import os
ROOT=Path(os.getenv('ROBOTWIN_CLEAN_ROOT','/ML-vePFS/shared/data/robotwin2.0/dataset-unzip'))
CAMS=['head_camera','left_camera','right_camera']
def paths():
 return sorted(ROOT.glob('*/aloha-agilex_clean_50/aloha-agilex_clean_50/data/episode*.hdf5'))
def uid(p):
 return p.parents[3].name+'__'+p.stem
def pixels(p):
 r=object.__new__(RoboTwinDataset)
 r.height,r.width=384,320
 r.camera_layout=r.cameras=CAMS
 with h5py.File(p,'r') as f:
  n=len(f['endpose/left_endpose'])
  assert n>1 and all(len(f['observation/'+c+'/rgb'])==n for c in CAMS)
  return np.stack([np.asarray(x) for x in r._read_multiview_frames(f,CAMS,0,n)])
MAN=D/'manifests'
STATS=MAN/'robotwin_demo_clean_openwam_legacy_stats.npy'
@lru_cache(None)
def episodes():
 import pyarrow.parquet as pq
 return pq.read_table(MAN/'episodes.parquet').to_pylist()
class StateReader(RoboTwinDataset):
 def _read_multiview_frames(self,f,cameras,start,end):
  return [None]*(end-start)
@lru_cache(100)
def reader(task,state=False):
 cls=StateReader if state else RoboTwinDataset
 r=cls(str(ROOT/task/'aloha-agilex_clean_50/aloha-agilex_clean_50/data'),split='train',task_name=task,
  normalization_stats_path=str(STATS),normalize_mode='min-max',
  num_frames=33,video_stride=4,window_stride=1,multiview=True,camera_layout=CAMS,
  embodiment='aloha-agilex',variant='clean_50',action_mode='eef',
  unify_action=True,unify_action_map=['0-9','34-43'],filter_static_segments=False)
 assert len(r._episode_files)==len(r._instructions)==50 and r._normalizer is not None
 return r,{Path(p).stem:i for i,p in enumerate(r._episode_files)}
