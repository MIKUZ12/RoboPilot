import json,sys
from pathlib import Path
import h5py
import numpy as np
from wan_v2_train_geometry import xml_camera,project
from wan_v2_val_intents import FROZEN
from v05_oracle_trajectory_scheduler import stages

def main(out):
    results=[]
    for case in json.loads((FROZEN/'manifest.json').read_text())['cases']:
        with h5py.File(case['hdf5']) as f:
            cam=xml_camera(f[f"data/demo_{case['demo']}"].attrs['model_file'])
        plans=[]
        for r in case['routes']:
            with np.load(FROZEN/Path(r['path']).name) as z:plans.append(dict(z))
        for i,p in enumerate(plans):
            for s in stages(p,case,plans[1-i] if case['kind']=='path' else None):
                for kind,a,b in [('Pick',s.start,s.grasp),('Place',s.grasp,s.last_interacting)]:
                    uv,ok=project(p['pad'][a:b+1],*cam)
                    if not ok.all():
                        bad=np.flatnonzero(~ok)
                        results.append(dict(kind=case['kind'],task=case['task'],demo=case['demo'],branch=i,operation=kind,
                                            object=s.name,start=a,end=b,invalid=len(bad),min_uv=uv.min(0).tolist(),max_uv=uv.max(0).tolist(),
                                            endpoints=uv[[0,-1]].tolist(),outside_indices=(bad+a).tolist()))
    (out/'val_out_of_image.json').write_text(json.dumps(results,indent=2))
    for r in results:print({k:v for k,v in r.items() if k!='outside_indices'})
if __name__=='__main__':main(Path(sys.argv[1]))
