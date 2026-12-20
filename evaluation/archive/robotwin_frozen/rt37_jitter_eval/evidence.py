"""Build compact after-action evidence exclusively from actual public camera images, end poses, commands and guidance."""
from pathlib import Path
import json,numpy as np,hashlib,io,base64
from PIL import Image,ImageDraw,ImageFont
from rt37_jitter_eval.common import sha,read,write,ARMS
from rt37_jitter_eval.kinematics import project
def jaw(states):
    q=states.reshape(-1,2,8)[:,:,3:7]
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    off=np.array([.12,0.,0.])
    t=2*np.cross(q[:,:,1:],off)
    return states.reshape(-1,2,8)[:,:,:3]+off+q[:,:,:1]*t+np.cross(q[:,:,1:],t)
def norm(x):return np.linalg.norm(x,axis=-1)
def terminal(f):
    import av
    with av.open(str(f/'replay.mp4')) as m:
        v=m.streams.video[0]
        if v.duration:m.seek(max(int(v.duration-2/v.time_base),0),stream=v)
        last=None
        for frame in m.decode(v):last=frame
        assert last is not None
        return last.to_image().crop((0,0,704,528)).resize((320,240))
def events(f):
    ep=read(f/'episode.json')
    assert ep['success']==(ep['termination']=='SUCCESS')
    steps=ep['steps']
    with np.load(f/'trace.npz',allow_pickle=False) as t:
        world,cmd,xy,g,jg=t['world_tcp'],jaw(t['command']),t['head_xy'],t['state'][:,[7,15]],t['command'][:,[7,15]]
        assert world.shape==(steps+1,2,3) and np.allclose(world,jaw(t['state']),atol=1.e-5)
    pos_err=norm(cmd-world[1:])*1000
    records=[]
    for i,ch in enumerate(ep['chunks']):
        l,h=ch['start'],ch['end']
        assert i==ch['chunk'] and 0<h-l<=32 and l==32*i
        r=dict(block=i,steps=[l,h],intent=ch['guide']['subtask'][:135])
        for a,arm in enumerate(ARMS):
            op=ch['guide'][arm]['update']
            ents=ch['active'][arm]['entities']
            act=norm(world[l:h+1,a]-world[l,a])*1000
            want=norm(cmd[l:h,a]-world[l,a])*1000
            item=dict(op=op,paths=[[e['kind'][0],*np.array(e['points'][-1]).round(3).tolist()] for e in ents],
                      at=ch['active'][arm]['issued'],xy=xy[[l,h],a].round(3).tolist(),
                      mm=np.round([want.max(),act.max(),pos_err[l:h,a].mean()],1).tolist(),
                      g=np.round([g[l,a],g[h,a],jg[l:h,a].min(),jg[l:h,a].max()],2).tolist())
            if arm in ch['fallbacks']:item['fallback']=ch['fallbacks'][arm]
            if op=='idle' and not ents and act.max()<2 and want.max()<2:
                item=dict(op='idle',g=item['g'][:2],still=True)
            r[arm]=item
        from .steering import approach
        for k,side in enumerate(ARMS):
            info=approach(xy[l:h+1,k],ch['active'],side)
            if info is not None:r[side]['approach']=info
        if 'check' in ch.get('planner',{}).get('review',{}):
            r['check']=ch['planner']['review']['check']
            r['cue']=ch['planner']['review']['cue'][:120]
        records.append(r)
    return dict(task=ep['task'],instruction=ep['instruction'],outcome=ep['termination'],executed=steps,limit=ep['step_limit'],blocks=records)
def sheet(f,ev):
    chunks=ev['blocks']
    indices=np.unique(np.round(np.linspace(0,len(chunks)-1,num=min(len(chunks),11))).astype(int)).tolist()
    panels=[]
    for k in indices:
        img=Image.open(f/'plans'/f'{k:03d}.jpg').convert('RGB')
        panels.append((img,'before block '+str(k)))
    end=f/'terminal.jpg'
    if not end.exists():end=f/'plans'/('%03d.jpg'%len(chunks))
    img=Image.open(end).convert('RGB') if end.exists() else terminal(f)
    panels.append((img,'after '+str(ev['executed'])+' steps'))
    canv=Image.new('RGB',(960,263*((len(panels)+2)//3)),(18,26,40))
    draw=ImageDraw.Draw(canv)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    except OSError:font=ImageFont.load_default()
    for k,(p,name) in enumerate(panels):
        x,y=320*(k%3),263*(k//3)
        canv.paste(p,(x,y))
        draw.text((x+7,y+241),name,fill='#f0f3f9',font=font)
    b=io.BytesIO();canv.save(b,format='JPEG',quality=94)
    return b.getvalue()
def pack(ep):
    x=events(ep)
    b=sheet(ep,x)
    return dict(evidence=x,image=base64.b64encode(b).decode(),image_sha256=hashlib.sha256(b).hexdigest(),
             trace_sha256=sha(ep/'trace.npz'),record_sha256=sha(ep/'episode.json'),movie_sha256=sha(ep/'replay.mp4'))
