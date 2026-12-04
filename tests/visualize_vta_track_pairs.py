"""Display actual generated frames beside the two requested paths; quantify wrist optical flow."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

OUT=Path(__file__).resolve().parents[2]/'experiments/vta-eef-trajectory'


def flow(v,t):
    frames=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in (v[0],v[t])]
    return cv2.calcOpticalFlowFarneback(*frames,None,.5,3,17,4,5,1.2,0)


def wrist_response(gen,gt):
    rows=[]
    for t in (4,8,12,16):
        pg=flow(gen[0,:,:,128:],t)-flow(gen[1,:,:,128:],t)
        tg=flow(gt[0,:,:,128:],t)-flow(gt[1,:,:,128:],t)
        valid=np.linalg.norm(tg,axis=-1)>1
        if not valid.any():continue
        p=pg[valid].ravel();g=tg[valid].ravel()
        rows.append(dict(t=t,pixels=int(valid.sum()),cos=float(p@g/max(np.linalg.norm(p)*np.linalg.norm(g),1e-10)),
            response=float(p@g/(g@g)),gen_rms_px=float(np.sqrt(np.mean(p*p))),gt_rms_px=float(np.sqrt(np.mean(g*g)))))
    return rows


def summarize(root,step,scale):
    panel=json.loads((OUT/'panel.json').read_text())
    folder=root/f'val_{step}_{scale:g}'
    im=Image.new('RGB',(128+256*4,144*len(panel['pairs'])))
    draw=ImageDraw.Draw(im)
    stats=[]
    for row,item in enumerate(panel['pairs']):
        ctx=item['context']
        with np.load(folder/f'pair_{ctx}.npz') as f:
            gen,gt,uv=f['generated'],f['gt'],f['uv']
        y=144*row
        im.paste(Image.fromarray(gt[0,0,:,:128]),(0,y+16))
        for coords,color in zip(uv,('cyan','orange'),strict=True):
            draw.line([(float(x),float(z+y+16)) for x,z in coords],fill=color,width=2)
        for col,(arr,label) in enumerate(((gt[0],'GT a'),(gen[0],'generated a'),(gt[1],'GT b'),(gen[1],'generated b'))):
            x=128+col*256
            im.paste(Image.fromarray(arr[16]),(x,y+16))
            draw.text((x,y),f'{label}  t=16   external | wrist',fill='white')
        draw.text((0,y),f'task {item["task"]} / {ctx}',fill='white')
        stats.append(dict(context=ctx,wrist_flow=wrist_response(gen,gt)))
    im.save(folder/'overview.jpg',quality=95)
    (folder/'wrist_flow.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    for decision in sorted(OUT.glob('stage*/decision.json')):
        d=json.loads(decision.read_text())
        summarize(decision.parent,d['step'],d['scale'])
