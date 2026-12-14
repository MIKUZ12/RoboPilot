"""Three consecutive forecasts for one unchanged left-arm EEF / object / EEF plan."""
from robopilot.dojo_gpm_view import OUT, BG, FORE, FAINT, LINE, TEAL, GOLD, zh, label, hot, tile
from PIL import Image, ImageDraw
import os
from pathlib import Path
import cv2
import numpy as np
import json

def strip(start):
    folder=OUT/'object'
    src=Path(os.environ['C']+'-object-terra')
    logs=json.loads((src/'guidance/cover_blocks/decisions.json').read_text())['decisions']
    chosen=logs[start:start+3]
    assert len({r['arms']['left']['plan'] for r in chosen})==1
    assert all(r['arms']['left']['segments']==chosen[0]['arms']['left']['segments'] for r in chosen)
    cap=cv2.VideoCapture(str(next((src/'videos/cover_blocks').glob('*_cam_head_*.mp4'))))
    base=chosen[0]['start']
    cap.set(cv2.CAP_PROP_POS_FRAMES,base)
    frames={}
    for t in range(base,base+97):
        ok,img=cap.read()
        if t%16==0:
            assert ok
            frames[t]=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    cap.release()
    panel=Image.new('RGB',(1560,1000),BG)
    g=ImageDraw.Draw(panel)
    label(g,24,30,'RoboPilot   /   40k    ·    cover_blocks',24,FORE,'-Bold')
    zh(g,585,30,'左臂完整计划与未来进度预测',22,TEAL)
    label(g,1533,30,chosen[0]['arms']['left']['plan'],20,FAINT,'Mono','rm')
    label(g,24,71,chosen[0]['subtask'],21,FORE,'-Bold')
    g.line((24,98,1536,98),LINE,2)
    for y,cn,en in [(237,'主相机实录','RGB'),(395,'接近','EEF 01'),(553,'杯子移动','OBJECT'),(711,'撤离','EEF 03'),(869,'活动实体','ACTIVE')]:
        zh(g,24,y-14,cn,20,FORE)
        label(g,24,y+16,en,15,FAINT,'Mono-Bold')
    for idx in range(7):
        t=base+16*idx
        i=max(0,(idx-1)//2)
        h=(idx-1)%2
        r=chosen[i]
        with np.load(folder/f'gpm_{start+i:04d}.npz') as z:
            if idx==0:
                cols=[*z['input_plan'][0,:3,:32],cv2.resize(z['reference'][0,1],(40,32),interpolation=cv2.INTER_AREA)]
            else:
                cols=z['prediction'][[0,1,2,9],h,:32]
        x=155+idx*199
        if idx in (1,3,5):
            g.line((x-6,108,x-6,952),LINE,2)
        label(g,x+94,121,f"t = {t}",18,FORE,'Mono-Bold','mm')
        if idx:
            label(g,x+94,147,f"from {r['start']}  +{16*(h+1)}",15,TEAL,'Mono','mm')
        else:
            zh(g,x+94,147,'输入与参考掩码',15,GOLD,'mm')
        panel.paste(Image.fromarray(frames[t]).resize((188,141),Image.Resampling.LANCZOS),(x,165))
        for k,field in enumerate(cols):
            panel.paste(tile(field,(188,150)),(x,320+k*158))
    zh(g,24,969,'离线重算。每两列来自一次新观测，预测未来两帧。右侧六列的热图均为模型输出。',17,FAINT)
    label(g,1178,969,'0',16,FORE,'Mono')
    panel.paste(Image.fromarray(hot(np.tile(np.linspace(0,1,298),(14,1)))),(1204,962))
    label(g,1514,969,'1',16,FORE,'Mono')
    panel.save(folder/f'progress_{base:03}_{base+96:03}.png')


if __name__=='__main__':
    strip(0)
    strip(22)
