"""Read synchronized Train RGB for portable-intent review before annotation."""
import argparse
import json
from pathlib import Path
import sqlite3

import h5py
import numpy as np
from PIL import Image,ImageDraw

from v21_build_operations import CATALOG, ADMITTED, settings
from v21_visualize_mode_compatibility import BG, CYAN, GOLD, GRAY, mixed_text, overlay
from wan_v2_train_geometry import pad_positions
from wan_v2_event_contract import condition_path, project_expanded
from scipy.spatial.transform import Rotation


def frames(row,s,e,crop):
    with h5py.File(row['path']) as f:
        source=json.loads(f.attrs['provenance'])
        assert (source['task'],source['episode'])==(row['task'],row['episode'])
        steps=sorted(set(np.linspace(s,e,4).round().astype(int)))
        front=f['agentview_rgb'][steps]; wrist=f['eye_in_hand_rgb'][steps]
        proprio=f['proprio'][s:e+1]
        p=pad_positions(proprio).mean(1)
        cam=f['camera_position'][s,0],f['camera_rotation'][s,0],f["camera_fovy"][0]
        uv,ok=project_expanded(p,*cam)
        return steps,front,wrist,uv,proprio,ok


def preview(out):
    settings()
    all_candidates=[]
    for rid,ops in ADMITTED.items():
        r=CATALOG[rid]
        if r['source']!='expert' or r['task']!=0:continue
        for o in ops:
            if o.get('object')=='flat_stove_1' and o['operation']=='PLACE' and o.get('event',{}).get('command') is not None:
                end=o['event']['command']
                if end-o['start']<3:continue
                all_candidates.append(dict(row=rid,episode=r['episode'],task=r['task'],s=o['start'],e=end,
                     release_observation=o['end'],source_operation=o['id']))
    (out/'knob_rgb_review_candidates.json').write_text(json.dumps(all_candidates,indent=2)+'\n')
    sheet_dir=out/'rgb_review';sheet_dir.mkdir(exist_ok=True)
    for b in range(0,len(all_candidates),4):
        cases=all_candidates[b:b+4]
        img=Image.new('RGB',(1168,300*len(cases)),BG);d=ImageDraw.Draw(img)
        for i,x in enumerate(cases):
            a=i*300
            steps,front,wrist,uv,q,ok=frames(CATALOG[x['row']],x['s'],x['e'],None)
            theta=(Rotation.from_rotvec(q[0,3:6]).inv()*Rotation.from_rotvec(q[-1,3:6])).magnitude()*180/np.pi
            travel=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).sum()*100
            mixed_text(d,(12,a+5),f"Task 0 / Train Demo {x['episode']}   obs {x['s']}–{x['e']}   手腕净旋转 {theta:.1f}°   末端累计路程 {travel:.1f} cm",
                       19,'white')
            for j,t in enumerate(steps):
                off=12+j*289
                img.paste(overlay(front[j],(condition_path(uv)[:,:2]*127) if ok.all() else None,uv[t-x['s']],None,128,False),(off,a+37))
                img.paste(Image.fromarray(wrist[j]).resize((128,128)),(off+130,a+37))
                # Wrist crop enlarges the archived view without re-rendering.
                img.paste(Image.fromarray(wrist[j]).crop((31,47,97,111)).resize((128,122)),(off+130,a+173))
                mixed_text(d,(off,a+170),f'obs {t}',15,GRAY)
        img.save(sheet_dir/f'knob_{b//4+1}.jpg',quality=94)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);preview(p.parse_args().out)
