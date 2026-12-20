"""Process-only substitution of three MDL locators with exact cached bytes.
No authored USD, camera configuration, material parameters or task logic are edited on disk.
"""
import os,json,hashlib,re
from pathlib import Path
base='https://omniverse-content-production.s3.us-west-2.amazonaws.com/'
asset='Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd'
source_sha='6c4b9ec4cd325f6e47d862b87e7dddbe9adc5e9a5aa0f04224c47d0f16a600a8'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def apply_assets(target=None):
    from pxr import Sdf,UsdUtils
    root=Path(os.environ['DE'])/'materials'
    entries=json.loads((root/'exact.json').read_text())
    assert len(entries)==9
    files={};textures=set()
    for item in entries:
        assert item['url']==base+item['rel'] and '..' not in item['rel']
        p=root/item['rel']
        assert p.is_relative_to(root) and sha(p)==item['sha256'] and p.stat().st_size==item['size']
        files[item['url']]=str(p)
        if p.suffix=='.mdl':
            for ref in re.findall(r'texture_2d\("(.+?\.png)"',p.read_text()):
                textures.add(str(p.parent/ref))
    assert textures==set(x for x in files.values() if x.endswith('.png')) and len(textures)==6
    src=Path(os.environ['DP'])/asset
    assert sha(src)==source_sha
    layer=Sdf.Layer.FindOrOpen(str(src))
    assert layer and not layer.dirty
    before=layer.ExportToString()
    hits=[]
    def local(path):
        if path in files:
            hits.append(path)
            return files[path]
        return path
    UsdUtils.ModifyAssetPaths(layer,local)
    assert len(hits)==3 and len(set(hits))==3 and all(x.endswith('.mdl') for x in hits)
    back=layer.ExportToString()
    for url in hits:
        assert files[url] in back and url not in back
        back=back.replace(files[url],url)
    assert back==before and layer.dirty and Sdf.Layer.Find(str(src))==layer
    receipt=dict(source=asset,original=source_sha,catalog=sha(root/'exact.json'),locators=sorted(hits),textures=len(textures),unchanged_elsewhere=True,verified=True)
    if target:Path(target).write_text(json.dumps(receipt,indent=2)+'\n')
    print("Verified local material cache: 3 identical MDL, 6 identical PNG, other USD fields unchanged",flush=True)
    return layer
if __name__=='__main__':apply_assets()
