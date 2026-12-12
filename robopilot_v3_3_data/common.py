import json,os
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent
BASE=Path('/ML-vePFS/novel_rd/jesse')
D=Path(os.getenv('D',BASE/'dataset/steers1/robodojo'))
H=D/'RoboDojo_hdf5_synced'
J=D/'sam3_dojo_export'
M=ROOT/'manifests'
R=ROOT/'reports'
S=ROOT/'processing_state'
A=ROOT/'annotations'
C=ROOT/'configs'
for d in (M,R,S,A,C): d.mkdir(exist_ok=True)
arms=['left','right']
cv2.setNumThreads(1)
def load(p):return json.loads(Path(p).read_text())
def save(p,x):
 t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)))
 t.replace(p)
def writepq(p,rows):
 import pyarrow as pa,pyarrow.parquet as pq
 t=p.with_suffix('.tmp')
 pq.write_table(rows if isinstance(rows,pa.Table) else pa.Table.from_pylist(rows),t,compression='zstd')
 t.replace(p)
def episodes():
 import pyarrow.parquet as pq
 return pq.read_table(M/'episodes.parquet').to_pylist()
def decode(x):
 return cv2.imdecode(np.frombuffer(x,np.uint8),cv2.IMREAD_COLOR)
