"""Index an existing RoboTwin unseen texture set for worker-side copy verification."""
from pathlib import Path
from hashlib import sha256
import os,json
assets=Path(os.environ['RP_SUPPORT'])/'assets'
bg=assets/'background_texture'
assert (assets/'objects').is_dir()
manifest={}
for i in range(1000):
    f=bg/'unseen'/str(i)
    assert f.is_file() and f.stat().st_size
    manifest[f.name]=dict(size=f.stat().st_size,sha256=sha256(f.read_bytes()).hexdigest())
assert len(list((bg/'unseen').iterdir()))==len(manifest)
for f,record in [(bg/'complete.json',dict(unseen=manifest)),(assets/'verified.json',dict(local_objects_directory=True))]:
    if f.exists():
        if f.parent==bg:
            prev=json.loads(f.read_text())['unseen']
            assert all(prev[k]['sha256']==v['sha256'] for k,v in manifest.items())
        continue
    with f.open('x') as h:json.dump(record,h,indent=2)
print('Indexed',len(manifest),'local textures. Object contents must be supplied by the benchmark installation.')
