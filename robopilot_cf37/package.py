from stage import *
import tarfile,io
release=D/'release'
def csvbytes(rows):
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return s.getvalue().encode('utf-8-sig')
def package(rows):
 path=release/rows[0]['shard'];tmp=path.with_suffix('.partial')
 if not path.exists():
  with tarfile.open(tmp,'w',dereference=True) as tar:
   content=csvbytes(rows);info=tarfile.TarInfo(rows[0]['task']+'/episodes.csv');info.size=len(content);tar.addfile(info,io.BytesIO(content))
   for row in rows:
    fn=row['path'];tar.add(D/'source'/fn,fn);tar.add(raw/row['manifest'],row['manifest'])
  tmp.replace(path)
 with tarfile.open(path) as tar:
  assert all(m.isfile() for m in tar)
  assert len(tar.getmembers())==51
  for r in rows:assert tar.getmember(r['path']).size==r['bytes']
  import cv2,numpy as np
  with h5py.File(tar.extractfile(rows[0]['path'])) as f:
   assert f['instruction'][()].decode()==rows[0]['instruction']
   for cam in ['cam_head','cam_left_wrist','cam_right_wrist']:
    assert cv2.imdecode(np.frombuffer(f['vision/'+cam+'/colors'][0],np.uint8),1).shape==(480,640,3)
 return path.stat().st_size
if __name__=='__main__':
 rows=list(csv.DictReader(open(raw/'episodes.csv',encoding='utf-8-sig')))
 prov={(r['task'],r['case']):r for r in csv.DictReader(open(raw/'provenance.csv',encoding='utf-8-sig'))}
 tasks={}
 for r in rows:
  r['shard']=r['task']+'.tar';r['path']=r.pop('combined_path').split('/',1)[1]
  r['release_index']=int(Path(r.pop('release_path')).stem.split('_')[-1])
  r['bytes']=(D/'source'/r['path']).stat().st_size
  p=prov[r['task'],r['case']];assert p['sha256']==r['sha256']
  r['collection_run']=p['run'];r['device']=p['device']
  tasks.setdefault(r['task'],[]).append(r)
 with cf.ThreadPoolExecutor(4) as pool:sizes=list(pool.map(package,tasks.values()))
 (release/'episodes.csv').write_bytes(csvbytes(rows))
 print(len(tasks),len(rows),sum(sizes))
