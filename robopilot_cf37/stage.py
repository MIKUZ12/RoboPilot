from pathlib import Path
import csv,os,subprocess,json,concurrent.futures as cf,time,shutil,h5py
import pyarrow as pa,pyarrow.parquet as pq
D=Path(__file__).resolve().parent; raw=D.parents[1]/'robodojo-a800-counterfactual'
env={k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy')}
def get(r):
 src=(raw/r['release_path']).resolve()
 file=D/'source'/Path(r['combined_path']).relative_to('combined')
 file.parent.mkdir(parents=True,exist_ok=True)
 tmp=file.with_suffix('.tmp')
 if not file.exists():
  if os.getenv('RP_CF_MOUNT') and src.is_relative_to(Path(os.environ['RP_CF_MOUNT'])):
   for j in range(3):
    proc=subprocess.run(['tosutil','cp',os.environ['RP_CF_URI'].rstrip('/')+'/'+str(src.relative_to(os.environ['RP_CF_MOUNT'])),str(tmp),'-p=2','-vchecksum','-f'],capture_output=True,env=env)
    if proc.returncode==0:break
    time.sleep(2)
   else:raise IOError((r['task'],r['case'],proc.stdout[-250:]))
  else:shutil.copyfile(src,tmp)
  with h5py.File(tmp) as f:
   assert f['instruction'][()].decode()==r['instruction']
   assert all(len(f['vision/'+cam+'/colors'])==int(r['steps'])for cam in ('cam_head','cam_left_wrist','cam_right_wrist'))
   m=json.loads(f.attrs['cf_manifest']);assert m['case']==int(r['case']) and m['task']==r['task']
  tmp.replace(file)
 return file.stat().st_size
if __name__=='__main__':
 rows=list(csv.DictReader(open(raw/'episodes.csv',encoding='utf-8-sig')))
 assert len(rows)==len(set(r['combined_path'] for r in rows))==875
 rows.sort(key=lambda r:(int(Path(r['combined_path']).stem.split('_')[-1]),r['task']))
 eps=[dict(task_name=r['task'],episode_uid=r['task']+'__'+Path(r['combined_path']).stem,episode_path=str(D/'source'/Path(r['combined_path']).relative_to('combined')),episode_length=int(r['steps']),case=int(r['case']),kind=r['kind'],instruction=r['instruction'],related_case=r['related_case'],manifest=r['manifest'],split='train') for r in rows]
 pq.write_table(pa.Table.from_pylist(eps),D/'manifests/episodes.parquet')
 with cf.ThreadPoolExecutor(12) as pool:
  n=0
  for i,s in enumerate(pool.map(get,rows),1):
   n+=s
   if i==1 or i%50==0:print(i,n,flush=True)
 print('staged',len(rows),n,flush=True)
