"""Explain V2.1 Expert mapping decisions with archived Train observations only."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

import h5py
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from idm_book_sim import local_model
from v2_event_final_build import RESYNC, lines, verify_held_interval
from wan_robomaster_v0_data import split
from wan_v2_event_contract import project_expanded

ROOT=Path('/ML-vePFS/novel_rd/jesse/experiments/v21-composable-3oMMrQPq')
PRESCRIPTION=ROOT.parent/'v2-event-phase1-final-prescription-bmFXhfPC'
CASES=[
    ('01','满足 MOVE_OPEN','3545:D0:3545:2','全段 OPEN、空手，未记录外部接触'),
    ('02','满足 GRASP','3623:D0:3623:2','同一目标奶酪盒，末段闭爪并确认抓稳'),
    ('03','满足 MOVE_CLOSED','3806:D0:3806:goal-v1.1','黑书持续夹持到达，保持 CLOSE'),
    ('04','满足 RELEASE','3732:D0:3732:3','黄杯先持物，后张爪脱手，放置谓词成立'),
    ('05','未匹配 · 抓取段夹杂其他接触','3589:D0:3589:2','同一目标奶酪盒。红标显示触发筛选的观察帧'),
    ('06','未匹配 · 历史 MOVE 含交互','3525:D0:3525:2','红标显示违反空手 OPEN 无接触的观察帧'),
    ('07','未匹配 · 释放前持物连续性未确认','3736:D0:3736:3','黄杯。红标显示 OPEN 前双指夹持标签中断'),
    ('08','未匹配 · 目标支撑终止','3838:D0:3838:goal-v1.1','黑书。红标为持物或自由空间条件不满足'),
    ('09','未匹配 · 释放确认帧缺少局部成功证据','3649:D0:3649:3','红标为确认脱手时刻，观察目标谓词条')]
FONT='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
W,H=880,610
GRAY='#a9bfd0'
CYAN='#4ce9ff'
GOLD='#ffd875'
RED='#ff6b68'
GREEN='#90eea7'
BG='#111a24'


@lru_cache(maxsize=None)
def font(s):return ImageFont.truetype(FONT,s)


@lru_cache(maxsize=None)
def latin(s):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',s)


def mixed_text(draw,xy,message,size,fill):
    x,y=xy
    for chunk in re.findall(r'[\x20-\x7e·–]+|[^\x20-\x7e·–]+',message):
        face=latin(size) if all(ord(c)<128 or c in '·–' for c in chunk) else font(size)
        draw.text((x,y),chunk,font=face,fill=fill,anchor='lt')
        x+=draw.textlength(chunk,font=face)


def connect():
    return sqlite3.connect(f'file:{ROOT/"operations.sqlite"}?mode=ro',uri=True)


def body_flags(row,f,names,j):
    with h5py.File(row['raw']) as raw:
        xml=raw[f"data/demo_{row['episode']}"].attrs['model_file']
        from hashlib import sha256
        assert sha256(xml.encode()).hexdigest()==row['raw_xml_sha256']
    model=mujoco.MjModel.from_xml_string(local_model(xml))
    body=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(b)) or 'world' for b in model.geom_bodyid]
    def group(b):
        return next((n for n in names if b==n or b.startswith(n+'_')),None)
    a=f['contact_geom_pairs'][:]; idx=f['contact_offsets'][:]
    obs=[]
    for t in range(len(idx)-1):
        events=[]
        for x,y in a[idx[t]:idx[t+1]]:
            for u,v in ((x,y),(y,x)):
                p,q=body[u],body[v]
                if q.startswith('robot0') or 'gripper0' in q:continue
                hand='gripper0' in p
                arm=p.startswith('robot0_link') and not p.startswith('robot0_link0')
                obj=group(q)
                if hand or arm:
                    # In event_op, touching a different task object is also disallowed.
                    bad=bool(arm or hand and (obj is None or j is not None and obj!=names[j]))
                    events.append(dict(part=p,other=q,bad_for_event=bad,other_target=obj))
        obs.append(events)
    return obs


def read_case(db,oid,source_ops,native,support_map,allow):
    op,r=db.execute("""SELECT o.record,e.source_json FROM operation o JOIN episode e ON e.rowid=o.rowid
                          WHERE o.id=? AND e.source='expert'""",(oid,)).fetchone()
    o,row=json.loads(op),json.loads(r)
    assert (o['task'],o['episode']) in allow
    legacy=source_ops[o['legacy_id']]
    s,e=o['start'],o['end']
    reason=o.get('compatibility_reason')
    with h5py.File(row['path']) as f:
        assert json.loads(f.attrs['provenance'])['source']=='expert'
        assert np.array_equal(f['archive_action_index'][s:e],np.arange(s+1,e+1))
        names=f['names'].asstr()[:].tolist()
        j=names.index(o['object']) if o['object'] is not None else None
        actions=f['actions'][:];q=f['proprio'][:];arm=f['arm_xyz'][:];xyz=f['objects'][:]
        held=f['held'][:].astype(bool);touch=f['touched'][:].astype(bool)
        camera=f['camera_position'][s,0],f['camera_rotation'][s,0],f['camera_fovy'][0]
        uv,_=project_expanded(arm[s:e+1],*camera)
        scenes=f['agentview_rgb'][s:e+1];wrists=f['eye_in_hand_rgb'][s:e+1]
        mo=np.unpackbits(f['mask_bits'][s:e+1,j+1],axis=-1,count=128).astype(bool) if j is not None else None
        causes=body_flags(row,f,names,j)
        pred=f['goal_predicates'][:].astype(bool)
        definitions=native[(o['task'],o['episode'])]['goals']
        goal_cols=[i for i,g in enumerate(definitions) if len(g)>2 and g[1]==o['object'] and g[0] in ('on','in')]
        if j is None:goal_cols=list(range(len(definitions)))
        goal=pred[:,goal_cols].all(1) if goal_cols else None
        # Task object external contacts are also a held-motion rejection signal.
        ext=np.zeros(len(q),bool)
        if j is not None:
            from v21_pre_audit_motion import contacts
            ext=contacts(row,f,names)[:,j+2]
    event=legacy.get('event') or {}
    c=event.get('command')
    command=np.r_[actions[s:e,6],actions[e-1,6]]
    held_this=held[:,j] if j is not None else held.any(1)
    touch_this=touch[:,j] if j is not None else touch.any(1)
    contact_other=(touch.sum(1)>touch_this).astype(bool) if j is not None else touch.any(1)
    gripper_width=np.abs(q[:,6:]).sum(-1)
    bad=np.zeros(len(q),bool);detail={}
    if reason=='other_contact':
        bad=np.asarray([any(x['bad_for_event'] for x in flag) for flag in causes])|contact_other
    elif reason=='not_open_empty_contact_clear':
        bad=held.any(1)|touch.any(1)|np.asarray([bool(f) for f in causes])
        bad[s:e]|=command[:-1]>=0
        detail.update(close_command_transitions=int((command[:-1]>0).sum()))
    elif reason=='release_continuity_unverified':
        assert c is not None
        bad[s:c+1]=~held_this[s:c+1]
        verify,bridges=verify_held_interval(s,c,j,held,touch,q,xyz,arm,actions,True)
        detail.update(open_command_t=c,bilateral_gaps_before_open=np.flatnonzero(bad).tolist(),
                      allowed_by_existing_short_gap_bridge=bool(verify),bridged_frames=bridges)
    elif reason=='hold_interrupted_or_external_support':
        bad=~held_this|ext|contact_other|(gripper_width>.077)
        detail['external_object_contact_frames']=np.flatnonzero(ext[s:e+1]).tolist()
        phys=support_map.get(o['row'],{}).get('frames',{}).get(o['object'],{})
        detail['support_force_evidence_at_end']=phys.get(str(e))
    elif reason=='local_target_goal_unverified':
        bad[e]=True
        if goal is not None:
            detail['goal_true_around_release_t']=np.flatnonzero(goal[max(s,e-12):min(len(goal),e+13)]).tolist()
            detail['goal_true_around_release_t']=[t+max(s,e-12) for t in detail['goal_true_around_release_t']]
    eligible=db.execute('SELECT COUNT(*) FROM baseline WHERE op=?',(oid,)).fetchone()[0]
    sel=bad[s:e+1]
    contact_count=Counter((x['part'],x['other']) for i in np.flatnonzero(sel)
                          for x in causes[s+i] if reason=='not_open_empty_contact_clear' or x['bad_for_event'])
    first=int(np.flatnonzero(sel)[0])+s if sel.any() else None
    report=dict(operation=oid,ep=o['episode'],task=o['task'],source='Train Expert',object=o['object'],
        original_kind=legacy['operation'],legacy_basis=legacy['basis'],terminal=legacy['terminal'],mode=o['mode'],
        rejection=reason,range=[s,e],first_flag=first,flag_frames=int(sel.sum()),physical_windows=eligible,
        confirmed_end_event=event,local_goal_definitions=[definitions[i] for i in goal_cols],
        goal_at_end=None if goal is None else bool(goal[e]),held_at_end=bool(held_this[e]),
        width_mm_at_end=float(gripper_width[e]*1000),original_op_legacy_windows=eligible,
        body_contacts_at_flagged_frames=[dict(part=a,other=b,frames=n) for (a,b),n in contact_count.most_common(8)],
        **detail)
    return dict(op=o,meta=report,scene=scenes,wrist=wrists,mask=mo,uv=uv,held=held_this[s:e+1],
        touch=touch_this[s:e+1],flags=sel,cmd=command,width=gripper_width[s:e+1]*1000,
        goal=None if goal is None else goal[s:e+1],event=event)


def overlay(arr,path,point,mask,size,flag):
    base=Image.fromarray(arr)
    if mask is not None:
        shade=np.zeros((128,128,4),np.uint8);shade[mask]=[55,225,126,95]
        base=Image.alpha_composite(base.convert('RGBA'),Image.fromarray(shade)).convert('RGB')
    base=base.resize((size,size),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(base)
    px=lambda p:tuple(float(x)*size/128 for x in p)
    if path is not None:
        pts=list(map(px,path))
        draw.line(pts,fill='#12333c',width=6)
        draw.line(pts,fill=CYAN,width=3)
        for i,a in enumerate(pts):
            if i%4==0:draw.ellipse((a[0]-2,a[1]-2,a[0]+2,a[1]+2),fill=CYAN)
        for i in (10,22):
            a,b=np.asarray(pts[i]),np.asarray(pts[i-2]);d=a-b
            if np.linalg.norm(d)>1:
                d=d/np.linalg.norm(d); n=d[::-1]*[-1,1]
                draw.polygon([tuple(a),tuple(a-10*d+4*n),tuple(a-10*d-4*n)],fill=CYAN)
        a,b=pts[0],pts[-1]
        draw.ellipse((a[0]-5,a[1]-5,a[0]+5,a[1]+5),outline='white',width=2)
        draw.polygon([(b[0],b[1]-7),(b[0]+7,b[1]),(b[0],b[1]+7),(b[0]-7,b[1])],fill=GOLD)
    if point is not None:
        x,y=px(point)
        col=RED if flag else 'white'
        draw.line((x-9,y,x+9,y),fill=col,width=2);draw.line((x,y-9,x,y+9),fill=col,width=2)
    if flag:draw.rectangle((1,1,size-2,size-2),outline=RED,width=3)
    return base


def timeline(draw,data,idx,x,y,w,small=False):
    n=len(data['cmd'])
    cmd=data['cmd']; goal=data['goal']
    close=cmd>0;close[-1]=False
    rows=[('指令 CLOSE',close,GOLD),('双指夹持',data['held'],GREEN),
          ('目标接触' if data['op']['object'] else '对象接触',data['touch'],CYAN),('目标谓词',goal,'#a7a7ff'),('审计标记',data['flags'],RED)]
    h=12 if small else 16;dy=h+7
    for j,(label,vals,col) in enumerate(rows):
        pos=y+j*dy;mixed_text(draw,(x,pos-2),label,13 if small else 15,GRAY)
        begin=x+88
        draw.rectangle((begin,pos,x+w,pos+h),fill='#293647')
        if vals is not None:
            for k in np.flatnonzero(vals):
                a=begin+int((w-88)*k/n); b=begin+int((w-88)*(k+1)/n)
                draw.rectangle((a,pos,max(a,b),pos+h),fill=col)
        if idx is not None:
            a=begin+int((w-88)*(idx+.5)/n);draw.line((a,pos-2,a,pos+h+2),fill='white',width=2)


def render(data,idx,tag,title,caption):
    o=data['op'];m=data['meta']; i=idx; s=m['range'][0]
    frame=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(frame)
    mixed_text(d,(25,13),f'{tag}  {title}',26,GREEN if o['mode'] else RED)
    mixed_text(d,(25,53),f'Train Task {m["task"]} / Demo {m["ep"]}    obs {m["range"][0]}–{m["range"][1]}    目标 {m["object"] or "未指定"}',17,'white')
    mixed_text(d,(25,80),f'历史操作 {m["original_kind"]}    Terminal GRIP {m["terminal"]}    审计结果 {m["mode"] or "保留历史语义"}',17,GRAY)
    for x,view,txt in ((25,'scene','外图 · 完整指令草图'),(465,'wrist','腕图 · 真实专家记录')):
        ext=view=='scene'
        frame.paste(overlay(data[view][i],o['path'] if ext else None,
                            data['uv'][i] if ext else None,data['mask'][i] if ext and data['mask'] is not None else None,
                            320,data['flags'][i]),(x,104))
        mixed_text(d,(x+326,113),txt[0:2],15,GRAY)
    cmd='段末，无后继动作' if i+1==len(data['cmd']) else ('下发 CLOSE' if data['cmd'][i]>0 else '下发 OPEN')
    mixed_text(d,(25,434),f'obs {s+i:03d}   {(s+i)/20:.2f} s   {cmd}   指宽 {data["width"][i]:.1f} mm',17,'white')
    mixed_text(d,(25,463),caption,17,GRAY)
    timeline(d,data,i,25,491,W-50,small=True)
    return frame


def write_video(path,data,tag,title,caption):
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r','20','-i','pipe:0','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        assert p.stdin is not None
        for i in range(len(data['cmd'])):p.stdin.write(render(data,i,tag,title,caption).tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError(f'video encoding failed for {path}')


def thumb(data,idx,label,size=428):
    image=Image.new('RGB',(size,346),BG);d=ImageDraw.Draw(image)
    o=data['op'];m=data['meta'];i=idx
    mixed_text(d,(12,8),label,18,GREEN if o['mode'] else RED)
    mixed_text(d,(12,34),f'Task {m["task"]} / Demo {m["ep"]}   obs {o["start"]+i}   终点 {m["terminal"]}',15,'white')
    for x,view in ((12,'scene'),(size//2+4,'wrist')):
        ext=view=='scene'
        image.paste(overlay(data[view][i],o['path'] if ext else None,data['uv'][i] if ext else None,
                            data['mask'][i] if ext and data['mask'] is not None else None,
                            190,data['flags'][i]),(x,58))
    timeline(d,data,i,12,252,size-25,small=True)
    return image


def counts(db,out):
    rows=db.execute("""SELECT b.rowid,b.t,b.reason FROM baseline b JOIN episode e ON b.rowid=e.rowid
                       WHERE source='expert' AND b.mode IS NULL""").fetchall()
    local=defaultdict(set)
    for row,s,e in db.execute("SELECT rowid,s,e FROM operation WHERE pool IN ('D1','D2','D3','D4')"):
        local[row].update(range(s,e-15))
    stats=Counter();reused=Counter()
    for row,t,reason in rows:
        stats[reason]+=1
        reused[reason]+=t in local[row]
    with (out/'拒绝原因统计.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['reason','windows','share_of_unmapped','with_legal_local_intent'])
        for k,n in stats.most_common():w.writerow([k,n,n/len(rows),reused[k]])
    return stats,reused


def main(out, pictures_only=False):
    legal=set(map(tuple,split('train')['experts']))
    native={(r['task'],r['episode']):r for r in lines(RESYNC/'expert_native.jsonl') if (r['task'],r['episode']) in legal}
    ops={r['id']:r for r in lines(PRESCRIPTION/'expert_operations_raw.jsonl.gz')}
    support={r['row']:r for r in lines(PRESCRIPTION/'physical_evidence.jsonl') if (r['task'],r['episode']) in legal}
    pictures=[];all_meta=[]
    with connect() as db:
        stats,reused=counts(db,out)
        for tag,title,oid,caption in CASES:
            data=read_case(db,oid,ops,native,support,legal)
            n=len(data['cmd']);m=data['meta']
            if data['flags'].any():
                i=int(np.flatnonzero(data['flags'])[0])
            else:
                event=data['event']
                i=max(0,min(n-1,event.get('t',m['range'][1])-m['range'][0]-2))
            frame=thumb(data,i,tag+'  '+title)
            pictures.append(frame)
            frames=sorted(set([0,n//4,n//2,3*n//4,n-1,i]))
            sheet=Image.new('RGB',(1284,692),BG)
            for k,j in enumerate(frames):sheet.paste(thumb(data,j,tag+'  '+title),((k%3)*428,(k//3)*346))
            sheet.save(out/f'{tag}_关键帧.jpg',quality=93)
            if not pictures_only:
                write_video(out/f'{tag}_双视角.mp4',data,tag,title,caption)
            all_meta.append(dict(m,example=tag,title=title,caption=caption,video=f'{tag}_双视角.mp4',
                                 contact_sheet=f'{tag}_关键帧.jpg'))
    for name,start,end,columns in [('满足四种Mode_总览.jpg',0,4,2),('不满足四种Mode_总览.jpg',4,9,3)]:
        dst=Image.new('RGB',(428*columns,346*2),BG)
        for i,img in enumerate(pictures[start:end]):dst.paste(img,((i%columns)*428,(i//columns)*346))
        dst.save(out/name,quality=94)
    (out/'案例证据.json').write_text(json.dumps(all_meta,ensure_ascii=False,indent=2)+'\n')
    print({k:(n,reused[k]) for k,n in stats.most_common()},flush=True)
    for x in all_meta:
        print(x['example'],x['title'],x['range'],x['first_flag'],x['goal_at_end'],x['held_at_end'],x['body_contacts_at_flagged_frames'][:3],flush=True)


if __name__=='__main__':main(Path(sys.argv[1]), pictures_only='--pictures-only' in sys.argv[2:])
