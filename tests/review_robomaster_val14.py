"""Render time-indexed visual evidence from the single generated Val movie and its reference."""
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from idm_book_data import RAW, ROOT

BASE=ROOT/'experiments/idm-asymmetric-r1/val_geometry_generation'
RENDER=BASE/'robomaster'
OUT=BASE/'conditions'
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)

def sheet(images,ncols,width,name):
    height=3*width//4
    cellh=height+25
    canvas=Image.new('RGB',(width*ncols,((len(images)+ncols-1)//ncols)*cellh),(22,22,22))
    draw=ImageDraw.Draw(canvas)
    for idx,(title,im) in enumerate(images):
        x=(idx%ncols)*width
        y=(idx//ncols)*cellh
        draw.text((x+7,y+3),title,font=FONT,fill='white')
        canvas.paste(Image.fromarray(im).resize((width,height),Image.Resampling.BICUBIC),(x,y+25))
    canvas.save(OUT/name,quality=94,subsampling=0)

def book_roi(frames):
    # The only manual registration is the known object in the starting RGB.
    mask = np.load(RENDER/'input/demo14_obj_mask.npy')
    yy, xx = np.where(mask)
    x0,y0,x1,y1 = int(xx.min())-4,int(yy.min())-4,int(xx.max())+5,int(yy.max())+5
    template = frames[0,y0:y1,x0:x1]
    search = 18
    matches=[]
    for i in range(9):
        region=frames[i,y0-search:y1+search,x0-search:x1+search]
        corr=cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv2.minMaxLoc(corr)
        matches.append(dict(frame=i,ncc=float(score),dx=x-search,dy=y-search))
    canvas=Image.new('RGB',(5*178,4*225),(22,22,22))
    draw=ImageDraw.Draw(canvas)
    for i in range(20):
        x,y=i%5*178,i//5*225
        draw.text((x+5,y+2),str(i),font=FONT)
        canvas.paste(Image.fromarray(frames[i,180:380,330:508]),(x,y+25))
    canvas.save(OUT/'contact_roi_00_19.jpg',quality=95)
    audit=dict(template_box_exclusive_xyxy=[x0,y0,x1,y1],search_radius_px=search,
               first_frame_template_matches=matches,contact_sheet_roi_exclusive_xyxy=[330,180,508,380])
    (OUT/'book_roi_measurements.json').write_text(json.dumps(audit,indent=2)+'\n')

def main():
    meta=json.loads((OUT/'condition.json').read_text())
    assert meta['task_id']==9 and meta['episode']==14
    times=meta['root_frames_37']
    with h5py.File(RAW,'r') as db:
        movie=db['data/demo_14/obs/agentview_rgb']
        ref=np.stack([movie[t][::-1] for t in times])
    keys=[0,6,12,18,24,30,36]
    sheet([(f'GT obs {times[i]}',ref[i]) for i in keys],4,280,'expert_keyframes.jpg')
    gen=np.load(RENDER/'clean_rgb.npy',allow_pickle=False,mmap_mode='r')
    assert gen.shape==(37,480,640,3) and gen.dtype==np.uint8
    book_roi(gen)
    sheet([(f'gen {i:02d}',im) for i,im in enumerate(gen)],6,224,'generated_filmstrip.jpg')
    pair=[]
    for i in keys:
        pair.extend([(f'gen {i:02d}',gen[i]),(f'GT obs {times[i]}',ref[i])])
    sheet(pair,4,300,'generated_expert_pairs.jpg')
    for start,end,name in [(0,20,'generated_00_19.jpg'),(20,37,'generated_20_36.jpg')]:
        sheet([(f'gen {i:02d}',gen[i]) for i in range(start,end)],4,300,name)
    print('VISUAL_EVIDENCE_READY',OUT/'generated_filmstrip.jpg',OUT/'generated_expert_pairs.jpg')

if __name__=='__main__':
    main()
