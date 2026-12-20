from pathlib import Path
from functools import lru_cache
from copy import copy
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
@lru_cache(None)
def episodes():
 return pq.read_table(D/'manifests/episodes.parquet').to_pylist()
@lru_cache(70)
def reader(task,state=False):
 from dataset37 import task_reader
 orig,_=task_reader(task)
 r=copy(orig)
 rows=[x for x in episodes() if x['task_name']==task]
 r._episode_files=[x['episode_path'] for x in rows]
 r._episode_lengths=[x['episode_length'] for x in rows]
 r._instructions=[x['instruction'] for x in rows]
 r._window_index=[(i,t) for i,n in enumerate(r._episode_lengths) for t in range(n-1)]
 if state:
  assert r._color_jitter is None
  r._video_at=lambda f,t:None
 return r,{Path(x).stem:i for i,x in enumerate(r._episode_files)}
