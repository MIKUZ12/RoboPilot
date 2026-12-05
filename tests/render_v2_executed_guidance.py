"""Draw logged V2 operation guidance and contact evidence on an exported execution."""
import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import h5py
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wan_v2_train_geometry import project, xml_camera
from v05_oracle_trajectory_scheduler import stable

FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
INK, CYAN, GOLD, WHITE = '#13232F', '#47E4F3', '#FFCE4D', '#FFFFFF'
NAMES = {'cream_cheese_1':'奶油奶酪盒', 'alphabet_soup_1':'字母汤罐',
         'white_yellow_mug_1':'白黄马克杯', 'porcelain_mug_1':'瓷杯'}


def pixels(uv):
    return (np.asarray(uv) + .5) * 4 - .5


def path_overlay(path):
    pts = pixels(path)
    assert pts.shape == (32, 2)
    overlay = Image.new('RGBA', (512, 512))
    d = ImageDraw.Draw(overlay)
    line = list(map(tuple, pts))
    for col,width in [(INK,6),(CYAN,3)]:
        d.line(line,fill=col,width=width,joint='curve')
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    if s[-1] > 35:
        for fraction in (.35,.7):
            j = int(np.searchsorted(s, fraction*s[-1])-1)
            a,b = pts[j:j+2]
            v = (b-a)/max(1e-9,np.linalg.norm(b-a))
            n = np.array([-v[1],v[0]])
            d.polygon([tuple(b+v*5),tuple(b-v*5+n*4),tuple(b-v*5-n*4)],fill=CYAN,outline=INK)
    x,y=line[0]; d.ellipse((x-6,y-6,x+6,y+6),outline=CYAN,width=3)
    x,y=line[-1]; d.polygon([(x,y-8),(x+8,y),(x,y+8),(x-8,y)],fill=GOLD,outline=INK)
    return overlay


def render(root,kind,task,demo,branch,diagnostic=False):
    def select(records):
        return next(r for r in records if (r['kind'],r['task'],r['demo'])==(kind,task,demo))
    ops = select(json.loads((root/'Val-v2-spatial.json').read_text())['pairs'])['branches'][branch]
    ref = root.parent.parent/'wan-robomaster-v0-fm-j7pJHGPN/Val-v0-frozen/manifest.json'
    case = select(json.loads(ref.read_text())['cases'])
    with h5py.File(case['hdf5']) as f:
        camera = xml_camera(f[f'data/demo_{demo}'].attrs['model_file'])
    m = json.loads((root/f'eval_10000/long/{kind}/{task}_{demo}/{branch}/metrics.json').read_text())
    rows = m['rows']; N = len(rows)
    uv, valid = project(np.array([r['pad_world'] for r in rows]),*camera)
    chunks=m['chunks']; starts=[c['t'] for c in chunks]
    assert starts==list(range(0,N,16))
    src=root/f'executed_videos_step10000/V2_10000_{kind}_{task}_{demo}_{branch}_executed.mp4'
    suffix='_guidance_contact' if diagnostic else '_guidance'
    out=src.with_name(src.stem+suffix+'.mp4')
    cap=cv2.VideoCapture(str(src))
    assert cap.get(cv2.CAP_PROP_FPS)==20 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==N==m['steps']
    graphics=[path_overlay(o['path']) for o in ops]
    fonts={s:ImageFont.truetype(FONT,s) for s in (20,22,26)}
    W,H,top=1024,718,92
    with tempfile.TemporaryDirectory(dir=out.parent) as tmpdir:
        tmp=Path(tmpdir)/out.name
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','20','-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            try:
                for i,row in enumerate(rows):
                    ok,bgr=cap.read(); assert ok and bgr.shape==(256,512,3) and row['t']==i+1
                    c=chunks[bisect_right(starts,i)-1]; name=c['object']
                    k,=[j for j,o in enumerate(ops) if (o['object'],o['terminal'])==(name,c['terminal'])]
                    o=ops[k]; obs=row['targets'][name]
                    image=Image.new('RGB',(W,H),INK)
                    views=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((W,512),Image.Resampling.LANCZOS)
                    image.paste(views,(0,top)); image.paste(graphics[k],(0,top),graphics[k])
                    d=ImageDraw.Draw(image)
                    def label(x,y,s,size,color=WHITE):
                        d.text((x,y),s,font=fonts[size],fill=color)
                    if valid[i]:
                        x,y=pixels(uv[i]);y+=top
                        for width,col in [(5,INK),(2,WHITE)]:
                            d.line((x-7,y,x+7,y),fill=col,width=width);d.line((x,y-7,x,y+7),fill=col,width=width)
                    label(16,8,f"{k+1}/{len(ops)}  {('抓取' if o['operation']=='Pick' else '放置')}{NAMES.get(name,name)}",26)
                    label(525,12,f"终点指令 {c['terminal']}     控制步 {i+1} / {N}",22,GOLD)
                    label(16,58,'外部相机 · 本段路径指令',20);label(525,58,'腕部相机 · 实际执行',20)
                    d.line((512,top,512,top+512),fill=INK,width=2)
                    label(16,616,'青线 / 箭头：路径与方向',20,CYAN)
                    label(337,616,'黄菱形：路径终点',20,GOLD)
                    label(610,616,'白十字：实测指垫中点',20)
                    held=stable(rows[max(0,i-5):i+1],name)
                    label(16,666,f"稳定夹持：{'是' if held else '否'}",20)
                    label(254,666,f"目标升高：{100*obs['z']:+.2f} cm",20)
                    label(564,666,f"双指接触且升高达 2 cm：{'是' if obs['lift'] else '否'}",20)
                    proc.stdin.write(image.tobytes())
                assert not cap.grab()
            finally:
                cap.release();proc.stdin.close()
            if proc.wait(): raise RuntimeError('encoding failed')
        check=cv2.VideoCapture(str(tmp))
        try:
            assert check.get(cv2.CAP_PROP_FPS)==20
            for i in range(N):
                ok,img=check.read(); assert ok and img.shape==(H,W,3)
            assert not check.grab()
        finally:check.release()
        os.replace(tmp,out)
    shutil.copyfile(out,Path('/mnt/data')/out.name)
    print(out.name,N,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    for spec in [('path',4,7,1),('order',7,19,1),('order',7,14,1),('order',4,10,1,True)]:
        render(args.root,*spec)
