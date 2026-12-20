"""Compare matched cover_blocks layouts, displaying only recorded evaluator states."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np


def render(base):
    entries=[]
    cv2.setNumThreads(2)
    for suffix,title in [('', 'No plan'), ('-terra','Terra / EEF'), ('-object-terra','Terra / EEF + cup')]:
        root=Path(str(base)+suffix)
        with (root/'closed.csv').open() as f:
            row,=[r for r in csv.DictReader(f) if r['task']=='cover_blocks']
        folder=Path(row['sim'])
        assert row['layout']=='0' and (folder/'exit').read_text().strip()=='0'
        step=int(root.name.split('step')[1].split('-')[0])
        assert f'Loading step {step}' in (folder.parent/'worker-0.log').read_text()
        trace=[json.loads(s) for s in (folder/'scoring.jsonl').read_text().splitlines()]
        assert len(trace)+1==int(row['views'])
        plans=[]
        for f in sorted((folder/'terra').glob('input_*.json')):
            plans.append(json.loads(f.read_text()))
        rec=dict(title=title, steps=len(trace), score=float(row['score']), success=row['success'],
                 stages=[(i+1,6-t['remaining']) for i,t in enumerate(trace) if t['remaining']!=t['prior']],
                 query_hits=[(i+1,t['query_hits']) for i,t in enumerate(trace) if any(t['query_hits'])],
                 decisions=len(plans),with_object=int(row.get('object_chunks',0)),
                 fallbacks=[(p['frame'],p['fallbacks']) for p in plans if p.get('fallbacks')],
                 result=row['result'])
        print({k:v for k,v in rec.items() if k!='result'})
        path,=Path(row['result']).parent.glob('*_cam_head_*.mp4')
        v=cv2.VideoCapture(str(path))
        assert v.isOpened()
        entries.append((rec, trace, plans, v))
    fps,={x[-1].get(5) for x in entries}
    n=max(len(trace)+1 for _,trace,_,_ in entries)
    out=base/'cover_comparison.mp4'
    tmp=out.with_suffix('.tmp.mp4')
    cmd=[os.environ.get('FFMPEG','ffmpeg'),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
         '-s','1440x464','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','3','-pix_fmt',
         'yuv420p','-profile:v','baseline','-preset','veryfast','-crf','16','-movflags','+faststart',str(tmp)]
    imgs=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for t in range(n):
            panels=[]
            for rec, trace, plans, v in entries:
                panel=np.full((464,480,3),(34,24,17),np.uint8)
                def text(x,y,label,c=(245,242,236),s=.57):
                    cv2.putText(panel,label,(x,y),0,s,c,1,cv2.LINE_AA)
                text(14,26,rec['title'],(249,235,132),.66)
                text(320,26,f"Final score {rec['score']:g}")
                ok, img = v.read()
                assert ok == (t<=len(trace))
                if not ok:
                    text(120,220,f"Ended at step {len(trace)}")
                else:
                    panel[39:399]=cv2.resize(img,(480,360),interpolation=cv2.INTER_AREA)
                    state=trace[t-1] if t else {}
                    text(14,425,f"Step {t:03}     Stages {6-state.get('remaining',6)}/6")
                    for i,(key,color) in enumerate(zip(('red','green','blue'),[(78,90,255),(121,230,123),(253,189,92)])):
                        x=284+i*68
                        cv2.circle(panel,(x,418),8,color,-1 if state.get(key,False) else 1,cv2.LINE_AA)
                        text(x+12,424,key[0].upper(),color)
                    s='Language only'
                    if plans:
                        plan=plans[min(t//32,len(plans)-1)]
                        pats=['-'.join('OBJ' if e['entity']=='OBJECT' else 'EEF' for e in a['segments']) if a else 'off' for a in plan['segments']]
                        s=f"L  {pats[0]}    R  {pats[1]}"
                    text(14,452,s,(202,185,167),.49)
                panels.append(panel)
            frame=np.hstack(panels)
            if t in (0,80,160,240,320,480,640,n-1):
                imgs.append(cv2.resize(frame,(900,290),interpolation=cv2.INTER_AREA))
            p.stdin.write(frame.tobytes())
        p.stdin.close()
        if p.wait(): raise RuntimeError('encode failed')
    for _,_,_,v in entries:v.release()
    v=cv2.VideoCapture(str(tmp))
    assert sum(iter(v.grab,False))==n
    v.release()
    tmp.replace(out)
    cv2.imwrite(str(base/'cover_comparison.jpg'),np.vstack(imgs))
    (base/'cover_results.json').write_text(json.dumps([a[0] for a in entries],indent=2))

if __name__=='__main__':
    render(Path(sys.argv[1]))
