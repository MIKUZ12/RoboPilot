from common import *
import pyarrow.parquet as pq
import subprocess,zipfile
from dataset import CollaborativeDataset
import torch
def final_check():
 summary=load(R/'summary.json')
 t=summary['totals']['counts']
 assert t['episodes']==len(episodes()) and not load(R/'failed_episodes.json')
 ds=CollaborativeDataset();assert len(ds)==t['windows']==t['frames']-t['episodes']
 assert len(CollaborativeDataset('val'))==0
 assert pq.ParquetFile(M/'interactions.parquet').metadata.num_rows==t['left']+t['right']
 choices={}
 for batch in ds.table.to_batches():
  for row in batch.to_pylist():
   if row['bucket'] not in choices:choices[row['bucket']]=row
  if len(choices)==3:break
 actual={}
 for name,row in choices.items():
  import pyarrow.compute as pc
  ix=pc.index(ds.table['bucket'],name).as_py();s=ds[ix]
  assert s['action'].shape==(32,80) and s['proprio'].shape==(1,80)
  assert s['complete_plan'].shape==(6,48,40)
  assert s['future_gpm_valid'].shape==(2,8,48,40)
  assert bool(s['plan_present'].any())==(name!='Base-replay')
  if name=='Base-replay':assert not s['future_gpm_valid'].any() and s['prompt']
  actual[name]=dict(index=ix,uid=row['episode_uid'],t=row['t'],action_valid=int(s['action_mask'].sum()),plan_present=s['plan_present'].tolist(),valid_pixels=int(s['future_gpm_valid'].sum()))
 assert len(actual)==3
 save(R/'loader_smoke.json',dict(samples=actual,n=len(ds),val=0))
 print('Loader',len(ds),actual)
def package():
 dest=Path('/mnt/data');dest.mkdir(exist_ok=True,parents=True)
 preview=R/'visualizations';preview.mkdir(exist_ok=True)
 for p in (R/'pilot_visualizations').glob('*__episode*'):
  link=preview/p.name
  if not link.exists():link.symlink_to(Path('..')/'pilot_visualizations'/p.name)
 for f in ['final_data_report.md','summary.json','annotation_coverage.json','pilot_gate_report.md','loader_smoke.json']:
  (dest/f).write_bytes((R/f).read_bytes())
 with zipfile.ZipFile(dest/'robopilot_v33_audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in [*R.glob('*.json'),*R.glob('*.md'),*C.glob('*.yaml'),*ROOT.glob('*.py'),*ROOT.glob('*.sh'),ROOT/'README.md',ROOT/'environment.txt',M/'source_manifest.json',M/'split_manifest.json',M/'episodes.parquet',M/'windows.parquet',M/'interactions.parquet',M/'episode_status.parquet',M/'robodojo_normalization_stats.npy',R/'projection.jpg',R/'pilot_visualizations'/'review.json',*list((R/'pilot_visualizations').rglob('review.jpg'))]:
   z.write(p,p.relative_to(ROOT))
  for p in (R/'pilot_visualizations'/'build_tower__episode_0000000').iterdir(): 
   if p.name!='review.jpg':z.write(p,p.relative_to(ROOT))
 with zipfile.ZipFile(dest/'robopilot_v33_audit.zip') as z:print('packaged',len(z.namelist()),'entries')
if __name__=='__main__':final_check();package()
