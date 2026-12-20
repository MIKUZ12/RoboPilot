"""Build self-contained side-by-side views from raw model GPM values, never interpolating time."""
import base64
import csv
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw
from robopilot.dojo_guidance import font

OUT = Path(os.environ['OUT'])
W,H=1440,960
FORE='#f2f7ff'
FAINT='#9eafc4'
TEAL='#63e6d1'
GOLD='#ffc074'
BG='#0d1623'
LINE='#2a3a4b'
cv2.setNumThreads(2)


def label(draw, x,y, text, size=18, color=FORE, face='', anchor='lm'):
    draw.text((x,y), text, fill=color, anchor=anchor, font=font(size,face))


def zh(d,x,y,text,size=18,color=FORE,anchor='lm'):
    label(d,x,y,text,size,color,'zh',anchor)


def hot(x):
    colors=np.array([[8,16,29],[23,74,119],[15,175,187],[123,228,173],[255,213,86],[255,248,222]])
    anchors=[0,.1,.25,.45,.7,1]
    return np.stack([np.interp(x, anchors, c) for c in colors.T],-1).astype('uint8')


def tile(field, size, underlay=None):
    raw=field[:32,:40]
    # Display range is always [0, 1]. Resize is spatial only.
    z=cv2.resize(np.clip(raw,0,1),size,interpolation=cv2.INTER_LINEAR)
    color=hot(z)
    if underlay is not None:
        gray=cv2.resize(cv2.cvtColor(underlay,cv2.COLOR_RGB2GRAY),size)
        color=np.clip(color+gray[:,:,None]*.18*(1-z[:,:,None]),0,255).astype('uint8')
    return Image.fromarray(color)


def draw_plan(src,arm):
    img=Image.fromarray(src).resize((320,240),Image.Resampling.LANCZOS)
    d=ImageDraw.Draw(img)
    for seg in arm['segments']:
        xy=[tuple(np.rint(np.asarray(p)/2).astype(int)) for p in seg['xy']]
        c=GOLD if seg['entity']=='OBJECT' else TEAL
        d.line(xy,'#0c1122',5)
        d.line(xy,c,3)
        x,y=xy[-1]
        d.ellipse((x-3,y-3,x+3,y+3),fill=c,outline=BG)
    return img


def compose(log, i, arm, n, pack, images, variant, plain=False, *, task='cover_blocks',step=40000,live=False):
    key=['left','right'][arm]
    plan=log['arms'][key]
    paths=plan['segments']
    slot=pack['slots'][arm,:len(paths)]
    assert all(pack['types'][arm,k] == (1 if path['entity']=='EEF' else 2) for k,path in enumerate(paths))
    fields=pack['prediction']
    ref=next((k for k,v in enumerate(paths) if v['reference']),None)
    im=Image.new('RGB',(W,H),BG)
    g=ImageDraw.Draw(im)
    start=log['start']
    label(g,24,29,f'RoboPilot   /   {step//1000}k   /   {task}',22,FORE,'-Bold')
    label(g,516,29,'GPM',20,TEAL,'-Bold')
    zh(g,578,29,'在线记录' if live else '离线重算',19,TEAL)
    label(g,756,29, 'EEF + OBJECT' if variant=='object' else 'EEF',19,GOLD,'-Bold')
    label(g,990,29,f"{key.upper()}   {plan['state']}   {plan['plan']}",18,FORE,'Mono-Bold')
    label(g,1415,29,f'{i+1:02} / {n:02}',18,FAINT,'Mono','rm')
    subtask=log['subtask']
    label(g,24,66,subtask,min(22,int(1350*22/font(22,'-Bold').getlength(subtask))),FORE,'-Bold')
    g.line((24,93,1416,93),LINE,1)
    zh(g,180,117,'主相机实录',18,FAINT,'mm')
    left=360
    cell=(W-16-left)//(len(paths)+1)
    centers=[left+cell*k+cell//2 for k in range(len(paths)+1)]
    for k,seg in enumerate(paths):
        name=seg['entity']
        label(g,centers[k],117,f"{k+1:02}    {name}",18,GOLD if name=='OBJECT' else TEAL,'-Bold','mm')
    zh(g,centers[-1],117,'参考掩码与未来活动实体',17,FAINT,'mm')
    for j,offset in enumerate((0,16,32)):
        y=136+254*j
        rgb=images.get(start+offset)
        if rgb is None:
            zh(g,180,y+117,'回合已结束，无实录',17,FAINT,'mm')
        else:
            img=draw_plan(rgb,plan) if not j else Image.fromarray(rgb).resize((320,240),Image.Resampling.LANCZOS)
            im.paste(img,(20,y))
        g.rounded_rectangle((25,y+5,330,y+33),radius=4,fill=BG)
        label(g,35,y+19,f"t{('+'+str(offset)) if j else ''}    {start+offset:03}",16,TEAL if not j else GOLD,'Mono-Bold')
        zh(g,316,y+19,'完整输入计划' if not j else '实录对照',16,FORE,'rm')
        for k,cx in enumerate(centers):
            is_ref=k==len(paths)
            if not j and is_ref and ref is None:
                zh(g,cx,y+117,'无参考掩码',17,FAINT,'mm')
                continue
            if j:
                f=fields[9+arm if is_ref else slot[k],j-1,:32]
            elif is_ref:
                f=cv2.resize(pack['reference'][arm,ref],(40,32),interpolation=cv2.INTER_AREA)
            else:
                f=pack['input_plan'][arm,k,:32]
            # All predicted tiles use the same current RGB for spatial reference, never future RGB.
            bg=None if plain or (is_ref and j==0) else images[start]
            im.paste(tile(f,(260,208),bg),(cx-130,y+2))
            tag=('ACTIVE' if is_ref else 'REMAIN') if j else ('MASK' if is_ref else 'INPUT')
            label(g,cx,y+228,f'{tag}    peak {np.max(f):.2f}',15,FAINT if not j else FORE,'Mono','mm')
        g.line((20,y+246,1418,y+246),LINE,1)
    zh(g,23,927,'首行为完整条件，下面两行为预测。左侧未来实录仅供对照。',17,FAINT)
    zh(g,697,927,'固定色标，亮度表示热图强度',16,FAINT)
    label(g,1030,927,'0',16,FORE,'Mono')
    im.paste(Image.fromarray(hot(np.tile(np.linspace(0,1,320),(14,1)))),(1050,920))
    label(g,1383,927,'1',16,FORE,'Mono')
    return im


def encode(folder, cards):
    target=folder/'gpm.mp4'
    tmp=target.with_suffix('.tmp.mp4')
    ff=os.environ.get('FFMPEG','ffmpeg')
    cmd=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-framerate','1/2','-i','-','-an','-r','20','-c:v','libx264','-threads','3',
         '-profile:v','baseline','-g','40','-pix_fmt','yuv420p','-preset','veryfast','-crf','15',
         '-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for path in cards:
            with Image.open(path) as im:
                p.stdin.write(im.convert('RGB').tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError('ffmpeg failed')
    v=cv2.VideoCapture(str(tmp))
    frames=sum(iter(v.grab,False))
    v.release()
    if frames!=len(cards)*40:
        raise ValueError((frames,len(cards)*40))
    tmp.replace(target)


def run(variant, suffix, live_run=None):
    src=Path(os.environ['C']+suffix) if live_run is None else Path(live_run)
    dest=OUT/variant
    with open(src/'closed.csv') as f:
        row=next(csv.DictReader(f))
    task=row['task']
    step=int(src.name.split('step')[1].split('-')[0])
    raw=dest if live_run is None else Path(row['sim'])/'terra/gpm'
    dest.mkdir(parents=True,exist_ok=True)
    logs=json.loads((src/'guidance'/task/'decisions.json').read_text())['decisions']
    if live_run is not None:
        assert len(list(raw.glob('gpm_*.npz')))==len(logs)
        (dest/'source.txt').write_text(str(raw)+'\n')
    cap=cv2.VideoCapture(str(next(Path(row['result']).parent.glob('*_cam_head_*.mp4'))))
    images={}
    for t in range(int(row['views'])):
        ok,rgb=cap.read()
        assert ok
        if t%16==0:
            images[t]=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
    cap.release()
    cards=[]
    stats=[]
    for i,r in enumerate(logs):
        with np.load(raw/f'gpm_{i:04}.npz') as pack:
            field=pack['prediction']
            assert field.shape==(11,2,48,40) and np.isfinite(field).all() and not field[:,:,32:].any()
            for arm,key in enumerate(('left','right')):
                a=r['arms'][key]
                if not a['plan']:
                    continue
                img=compose(r,i,arm,len(logs),pack,images,variant,task=task,step=step,live=live_run is not None)
                path=dest/f"step_{r['start']:03}_{key}.png"
                img.save(path,compress_level=2)
                cards.append(path)
                for j,off in enumerate((16,32)):
                    for k,s in enumerate(a['segments']+[dict(entity='ACTIVE')]):
                        active=s['entity']=='ACTIVE'
                        slot=9+arm if active else int(pack['slots'][arm,k])
                        field=pack['prediction'][slot,j,:32]
                        stats.append(dict(t=r['start'],plan=a['plan'],arm=key,offset=off,
                                          slot=slot,entity=s['entity'],min=float(field.min()),
                                          peak=float(field.max()),raw_sum=float(field.sum()),
                                          input_peak=None if active else float(pack['input_plan'][arm,k].max())))
    with open(dest/'fields.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print(variant,len(cards),'cards',flush=True)
    encode(dest,cards)
    return cards


def gallery(groups,live_step=None):
    records=[]
    for name,paths in groups.items():
        for p in paths:
            from io import BytesIO
            buf=BytesIO()
            with Image.open(p) as im:
                im.save(buf,'JPEG',quality=92,subsampling=0)
            records.append([name,p.stem,base64.b64encode(buf.getvalue()).decode()])
    page="""<!doctype html><html lang="zh"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboPilot 40k · GPM</title>
<style>body{background:#080e18;color:#e3edf7;font:15px system-ui;margin:0}main{max-width:1440px;margin:auto;padding:0 12px}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px auto}
select,button{color:#f3f8ff;background:#19293d;padding:8px;border:1px solid #35506c;border-radius:6px}
button:hover{cursor:pointer;background:#245170}input{flex:1;min-width:130px;accent-color:#65e4ca}img{width:100%;max-height:81vh;object-fit:contain}
p{color:#a7b8ce;font-size:14px;line-height:1.6}strong{color:#65e4ca}</style>
<main><nav><strong>40k · GPM</strong>
<select id="variant"><option value="object">EEF + Object</option><option value="eef">EEF</option></select>
<button id="prev">← 上一张</button><button id="next">下一张 →</button>
<button id="play">播放</button><input id="range" type="range" min="0" step="1" value="0"><span id="position"></span></nav>
<img id="view" alt="当前计划、未来两帧预测和仿真实录">
<p>左右键翻页。双臂同时有计划时，每臂独立展示一张。第一行是完整输入，下面是模型在当前观测下对未来第 16、32 步的预测。
左侧为实录，仅供对照。每张热图以同一张当前观测作为暗色背景，参考掩码除外。峰值是原始网格最大值，不能作为完成百分比。
基于存档 JPEG 和状态离线重算，未重跑仿真。未来状态只在展示时使用。</p></main>
<script>const rows=__DATA__; const el=x=>document.getElementById(x);let list=[],timer=0;
function show(n){n=Math.max(0,Math.min(list.length-1,n));el('range').value=n;
el('view').src='data:image/jpeg;base64,'+list[n][2];el('position').textContent=(n+1)+' / '+list.length;}
function change(){list=rows.filter(x=>x[0]===el('variant').value);el('range').max=list.length-1;show(0)}
function move(d){show(+el('range').value+d)}el('variant').onchange=change;el('range').oninput=e=>show(+e.target.value);
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
el('play').onclick=()=>{if(timer){clearInterval(timer);timer=0;el('play').textContent='播放'}else{
timer=setInterval(()=>show((+el('range').value+1)%list.length),2000);el('play').textContent='暂停'}};
document.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();move(e.key==='ArrowLeft'?-1:1)}};change()</script></html>"""
    if live_step:
        page=page.replace('40k',f'{live_step//1000}k').replace('基于存档 JPEG 和状态离线重算，未重跑仿真。','直接记录闭环推理时输出的 GPM。')
        page=page.replace('>EEF + Object</option>', '>cover_blocks · EEF + Object</option>').replace('>EEF</option>', '>cover_blocks · EEF</option><option value="fold">fold_clothes · EEF</option>')
    (OUT/'index.html').write_text(page.replace('__DATA__',json.dumps(records)))


if __name__=='__main__':
    gallery({'object':run('object','-object-terra'),'eef':run('eef','-terra')})
