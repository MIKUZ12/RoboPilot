"""Isolated policy sensitivity analysis. Only the task-level veto is bypassed."""
from common import *
import process,windows,gpm
import tempfile,inspect,concurrent.futures,shutil
from collections import Counter
import pandas as pd
O=ROOT/'recovery'
def check(r):
 uid=r['episode_uid'];d=A/uid
 with tempfile.TemporaryDirectory() as name:
  stage=Path(name)/uid;stage.mkdir()
  for f in ['eef_tracks.npz','object_tracks.npz']:(stage/f).symlink_to(d/f)
  # Reuse the exact implementation and change only this explicit line in memory.
  src=inspect.getsource(process.annotate)
  line=next(s for s in src.splitlines() if "assoc['reasons'].append('deformation_rotation_tool_or_handoff_ambiguous')" in s)
  ns=vars(process).copy()
  exec(src.replace(line,"   pass"),ns)
  v=ns['annotate'](r,stage,'policy_probe')
  before=gpm.A;gpm.A=stage.parent
  try:
   sample=windows.bucket(windows.metadata(r),load(R/'intent_distribution.json')['cut'])
  finally:gpm.A=before
  counts=Counter(sample['bucket'].to_pylist())
  return dict(task=r['task_name'],uid=uid,plans=v['plans'],core=counts['Guided-core'],transition=counts['Guided-transition'],base=counts['Base-replay'])
if __name__=='__main__':
 from audit_recovery import zero
 with concurrent.futures.ProcessPoolExecutor(12) as pool:
  a=pd.DataFrame(pool.map(check,[r for r in episodes() if r['task_name'] in zero],chunksize=5))
 a.to_csv(O/'policy_probe.csv',index=False)
 print(a.groupby('task')[['plans','core','transition','base']].sum().to_string())
 print(a[['plans','core','transition','base']].sum(),(a.core+a.transition>0).sum())
