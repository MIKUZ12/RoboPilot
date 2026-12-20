"""Render Terra proposals beside recorded WAM inputs without replaying the policy.

Usage: FFMPEG=/path/to/ffmpeg python robopilot/dojo_guidance.py RUN_DIR ...
"""
import csv
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARMS = ('left', 'right')
COLORS = ('#48ecff', '#ffac55')
WHITE, SECONDARY, DARK = '#f4f7fa', '#bac9d7', '#101923'
W, H = 1344, 752
FF = os.environ.get('FFMPEG', 'ffmpeg')
cv2.setNumThreads(2)


@lru_cache(None)
def font(size, face=''):
    if face == 'zh':
        path = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    else:
        path = '/usr/share/fonts/truetype/dejavu/DejaVuSans' + face + '.ttf'
    return ImageFont.truetype(path, size)


def read(path):
    return json.loads(path.read_text())


def decisions(root):
    ep = root / 'episode_0000'
    offset = 0
    active = {}
    for i, log in enumerate(sorted(root.glob('input_*.json'))):
        inp = read(log)
        chunk = read(ep / f'chunk_{i:04}_wam.json')
        file, = ep.glob(f'decision_{i:04}_*.json')
        d = read(file)
        assert i == inp['frame'] == chunk['decision']
        assert d['subtask'] == chunk['subtask'] and d['coordinate_frame'] == 'vlm_tshape'
        assert d['image']['head_panel_xyxy'] == [0, 0, 640, 512]
        assert d['image']['sent_shape'] == [768, 640, 3]
        img = ep / f'codex_workspace/observations/decision_{i:04}/cam_head.jpg'
        data = {}
        for j, arm in enumerate(ARMS):
            pid = inp['plans'][arm]
            raw = d['coarse_trajectories'][arm] or []
            moving = any(p != raw[0] for p in raw)
            seg = inp['segments'][j]
            assert bool(pid) == moving == bool(seg)
            path, parts = [], []
            ref = None
            state = 'OFF'
            if pid:
                assert seg['arm'] == arm
                items = seg['segments']
                refs = {part['reference'] for part in items if part['reference']}
                assert len(refs) <= 1
                ref = next(iter(refs),None)
                state = 'KEEP' if pid == active.get(arm, {}).get('id') else 'ISSUE'
                if state == 'KEEP':
                    assert d[arm+'_update'] == 'keep' and seg == active[arm]['seg']
                else:
                    assert pid == f'{arm}_{i}'
                    if not any(part['entity']=='OBJECT' for part in items):
                        requested = [raw]
                        if d.get(arm+'_next_eef'):
                            requested.append(d[arm+'_next_eef'])
                        assert len(items) == len(requested)
                        for item, pts in zip(items, requested):
                            np.testing.assert_allclose(item['path'], np.array(pts)*[320,384]-.5)
                    else:
                        requested = [d[arm+'_'+k] for k in ('approach','object_path','withdraw')
                                     if d.get(arm+'_'+k) and len(set(map(tuple,d[arm+'_'+k])))>1]
                        assert len(items)==len(requested)
                        for part,pts in zip(items,requested):
                            np.testing.assert_allclose(part['path'], np.array(pts)*[320,384]-.5)
                for item in items:
                    path = ((np.array(item['path'])+.5)*[640/320,480/256]-.5).tolist()
                    parts.append(dict(entity=item['entity'],xy=path,reference=item['reference']))
                if len(parts)>1:
                    path = None
            assert bool(ref) == any(inp['masks'][j])
            active[arm] = dict(id=pid, seg=seg)
            data[arm] = dict(state=state, plan=pid, reference=ref,
                             continuation_xy=(np.asarray(d.get(arm+'_next_eef') or []).reshape(-1,2)*[640,720]-.5).tolist(),
                             proposed_xy=(np.asarray(raw).reshape(-1,2)*[640,720]-.5).tolist(),
                             effective_xy=path,segments=parts)
        yield dict(decision=i, start=offset, object_enabled=inp.get('object_enabled',False), fallback=inp.get('fallbacks',{}), subtask='  /  '.join(filter(None,[d['subtask'],d.get('next_subtask')])),
                   adaptive=inp.get('adaptive',False),next_subtask=d.get('next_subtask'),reason=d['reason'],
                   boxes_xyxy=(np.asarray(d['target_bboxes']).reshape(-1,4)*[640,720,640,720]).tolist(),
                   arms=data, image=str(img), source=str(file), model_input=str(log))
        offset += chunk['returned_steps']


def path_overlay(draw, pts, color, shift):
    if not pts:
        return
    xy = [(int(round(x))+shift, int(round(y))+116) for x,y in pts]
    def dot(pt, r, fill, edge):
        x, y = pt
        draw.ellipse((x-r,y-r,x+r,y+r), fill, edge, width=2)
    if len(set(xy)) == 1:
        dot(xy[0], 8, None, DARK)
        dot(xy[0], 6, None, color)
        return
    draw.line(xy, DARK, 8, joint='curve')
    draw.line(xy, color, 4, joint='curve')
    for pt in xy[1:-1]:
        dot(pt, 3, WHITE, DARK)
    dot(xy[0], 5, color, DARK)
    end = np.array(xy[-1])
    delta = next(end-p for p in reversed(xy) if tuple(p) != tuple(end))
    u = delta / np.linalg.norm(delta)
    normal = np.array([-u[1], u[0]])
    for scale, c in [(1.3, DARK), (1, color)]:
        points = [end+u*4*scale, end+(-u*9+normal*7)*scale, end+(-u*9-normal*7)*scale]
        draw.polygon([tuple(np.rint(p).astype(int)) for p in points], c)


def layout(r, step, count):
    im = Image.new('RGB', (W,H), DARK)
    g = ImageDraw.Draw(im)
    def text(x,y,t,sz=18,c=WHITE,face=''):
        g.text((x,y), t, font=font(sz,face), fill=c, anchor='lm')
    text(24,28,f'RoboPilot   /   {step}   /   {r["task"]}',21,WHITE,'-Bold')
    text(688,28,f"TERRA    {r['decision']+1:02} / {count:02}",18,SECONDARY,'Mono-Bold')
    text(24,63,r['subtask'],min(22, int(1280*22/max(1,font(22,'-Bold').getlength(r['subtask'])))),WHITE,'-Bold')
    text(24,97,'Terra',17,COLORS[0],'-Bold')
    text(85,97,'夹爪路径建议和当前目标框',17,WHITE,'zh')
    text(688,97,'WAM',17,COLORS[0],'-Bold')
    text(748,97,'实际输入的完整路径',17,WHITE,'zh')
    if r.get('adaptive'):
        text(978,97,'浅黄为第二段路径',17,'#ffe785','zh')
    if r['object_enabled']:
        text(976,97,'绿色为杯子目标路径',17,'#82fa73','zh')
    with Image.open(r['image']) as src:
        assert src.size == (640,480)
        im.paste(src,(24,116))
    for box in r['boxes_xyxy']:
        l,t,x,y = [round(v) for v in box]
        for a in range(l,x,12):
            for b in (t,y):
                g.line((24+a,116+b,24+min(a+6,x),116+b),'#ffeb8d',2)
        for b in range(t,y,12):
            for a in (l,x):
                g.line((24+a,116+b,24+a,116+min(b+6,y)),'#ffeb8d',2)
    # Draw the static condition once. Only the camera and time advance within a chunk.
    layer = Image.new('RGBA',(W,H))
    lg = ImageDraw.Draw(layer)
    for j,arm in enumerate(ARMS):
        a = r['arms'][arm]
        color = COLORS[j]
        path_overlay(g,a['proposed_xy'],color,24)
        path_overlay(g,a.get('continuation_xy'), '#ffe785',24)
        for k,segment in enumerate(a['segments']):
            stroke = '#82fa73' if segment['entity']=='OBJECT' else color
            if r.get('adaptive') and k==1:
                stroke='#ffe785'
            path_overlay(lg,segment['xy'],stroke,688)
        pattern=' / '.join(s['entity'] for s in a['segments'])
        if pattern:
            text(385,625+36*j,pattern,16,WHITE,'Mono')
        y = 625+j*36
        text(24,y,['左臂','右臂'][j],19,color,'zh')
        text(84,y,arm.upper(),17,color,'-Bold')
        proposed = a['proposed_xy']
        moving = len(set(map(tuple,proposed)))>1
        text(180,y, f"{len(proposed)}{('+'+str(len(a['continuation_xy']))) if a.get('continuation_xy') else ''} TCP points"  if moving else ('Stationary' if proposed else 'No path'),18)
        text(688,y,a['state'],18,color,'Mono-Bold')
        origin = int(a['plan'].split('_')[1])+1 if a['plan'] else None
        text(784,y,f'Plan {origin:02}' if origin else '—',18,WHITE,'Mono')
        if a['reference']:
            text(950,y,'Reference mask',17,SECONDARY)
            ref_step = int(a['reference'].split('_')[0])+1
            text(1108,y,f'ON   /   decision {ref_step:02}',17,WHITE,'Mono')
        else:
            text(950,y,'No reference mask',17,SECONDARY)
    text(24,703,'实心点为起点，箭头为方向，空心圈表示静止建议。' if not r.get('draw_tcp') else '白十字为夹爪投影估计，实心点为路径起点，箭头为方向。',16,SECONDARY,'zh')
    for x,key,name in [(688,'ISSUE','新计划'),(890,'KEEP','沿用原计划'),(1110,'OFF','无路径条件')]:
        text(x,703,key,16,WHITE,'Mono-Bold')
        text(x+62,703,name,16,SECONDARY,'zh')
    im.paste(layer,(0,0),layer)
    return np.array(im), np.array(layer.getchannel('A').crop((688,116,1328,596)))==0


def verify(p, n):
    v = cv2.VideoCapture(str(p))
    assert v.isOpened() and sum(iter(v.grab,False)) == n, p
    v.release()


def render(run, row):
    sim = Path(row['sim'])
    src, = Path(row['result']).parent.glob('episode_0000000_cam_head_*.mp4')
    logs = list(decisions(sim/'terra'))
    out = run/'guidance'/row['task']
    out.mkdir(exist_ok=True,parents=True)
    v = cv2.VideoCapture(str(src))
    n, fps = int(row['views']), v.get(cv2.CAP_PROP_FPS)
    assert logs and fps > 0 and logs[-1]['start'] < n
    observed = None
    if row['task']=='cover_blocks':
        from dojo_follow import observed as tcp_positions
        observed = tcp_positions(sim/'terra',row['task'])
    step = run.name.split('step')[1].split('-')[0]
    mp4 = out/'terra_guidance.mp4'
    tmp = mp4.with_suffix('.tmp.mp4')
    cmd = [FF,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
           '-r',str(fps),'-i','-','-an','-c:v','libx264','-profile:v','baseline',
           '-pix_fmt','yuv420p','-preset','veryfast','-threads','3','-g','32',
           '-crf','16','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j,r in enumerate(logs):
            r['task'] = row['task']
            r['draw_tcp'] = observed is not None
            base, clear = layout(r,step,len(logs))
            stop = logs[j+1]['start'] if j+1<len(logs) else n
            r['end_inclusive'] = stop-1
            for t in range(r['start'],stop):
                ok,img = v.read()
                assert ok and img.shape == (480,640,3)
                frame = base.copy()
                rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
                frame[116:596,688:1328][clear] = rgb[clear]
                if observed is not None and t<len(observed):
                    for z, point in enumerate(observed[t]):
                        loc=tuple(np.rint(point).astype(int)+[688,116])
                        cv2.drawMarker(frame,loc,(0,0,0),cv2.MARKER_CROSS,17,4)
                        cv2.drawMarker(frame,loc,(255,255,255),cv2.MARKER_CROSS,15,2)
                cv2.putText(frame,f'STEP   {t:03} / {n-1:03}',(1110,35),0,.63,(210,222,235),1,cv2.LINE_AA)
                for k,rec in enumerate(logs):
                    x = 24 + round(1296*rec['start']/n)
                    end = 24 + round(1296*(logs[k+1]['start'] if k+1<len(logs) else n)/n)-3
                    frame[730:736,x:end] = (70,95,115)
                    frame[730:736,x:min(end,24+round(1296*(t+1)/n))] = (72,236,255)
                if t==r['start']:
                    r['head_mean_abs_diff'] = round(float(cv2.absdiff(img,cv2.imread(r['image'])).mean()),3)
                    if not cv2.imwrite(str(out/f'decision_{j+1:02}_step_{t:03}.png'),frame[:,:,::-1]):
                        raise IOError('Cannot write decision image')
                proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('MP4 encoding failed')
    assert not v.read()[0]
    v.release()
    verify(tmp,n)
    tmp.replace(mp4)
    (out/'decisions.json').write_text(json.dumps(dict(step=step,fps=fps,frames=n,source=str(src),
        coordinates='640x480 head RGB pixels. Log decision index, plan suffix and frame are zero-based. UI decisions and plan numbers are one-based.',
        decisions=logs),indent=2))
    print(mp4, n, len(logs), 'max head MAE',max(r['head_mean_abs_diff'] for r in logs),flush=True)
    tmp = mp4.with_suffix('.tmp.webm')
    subprocess.run([FF,'-nostdin','-v','error','-y','-threads','2','-i',str(mp4),'-c:v',
                    'libvpx','-threads','3','-deadline','realtime','-cpu-used','5','-crf','9',
                    '-b:v','3400k','-g','32',str(tmp)],check=True)
    verify(tmp,n)
    tmp.replace(mp4.with_suffix('.webm'))


if __name__ == '__main__':
    for directory in map(Path,sys.argv[1:]):
        with (directory/'closed.csv').open() as f:
            for row in csv.DictReader(f):
                if row.get('decisions'):
                    render(directory,row)
