"""Compute only public post-episode movement summaries. No internal simulator coordinates."""
from stage import DL,E,DE,DH,DP,read,write
from memory37 import sha,load,digest
import json,base64,numpy as np,cv2,time,pathlib,re,os
cv2.setNumThreads(1)
def xyz(v):
    return v[...,[1,0,2]]*[-1,1,1]
def project(x):
    # arx_x5 static intrinsics, same camera calibration as Steer-S1.
    c,s=np.cos(np.pi/6),np.sin(np.pi/6)
    X,Y,Z=np.moveaxis(x,-1,0)
    z=s*(Y+.41)-c*(Z-1.308)
    return np.stack([320+288.132541*X/z,240-288.132541*(c*(Y+.41)+s*(Z-1.308))/z],-1)
def measure(folder,res):
    scene=read(folder/'scene.json');b=read(folder/'blocks.json')
    x=np.load(folder/'public.npz')
    N=res['steps']
    obs=x['tcp'].astype(float).reshape(N,2,10)
    cmd=x['cmd_tcp'].astype(float).reshape(-1,2,10)[:N]
    assert np.isfinite(obs).all() and np.isfinite(cmd).all()
    tcp=xyz(obs);motion=xyz(cmd)
    uv=project(tcp)/[640,720]
    blocks=[]
    for i,j in enumerate(b):
        q=read(folder/'terra'/("input_%04d.json"%j['decision']))
        t=32*i;k=min(t+32,N)
        item=dict(block=i,memory=j.get('review_use'),cue=j.get('review_cue'),span=[t,k],mode=j['mode'],subtask=j['subtask'],fallbacks=j['fallbacks'])
        for a,name in enumerate(('left','right')):
            z=tcp[t,a];v=motion[t:k,a];w=tcp[t+1:k+1,a]
            err=lambda t:np.linalg.norm(t,axis=-1)*1000
            seg=q['segments'][a]
            active=[] if not seg else [[p['entity'],*np.round((np.asarray(p['path'])[[0,-1]]+.5)/[320,384],3).tolist(),p.get('reference') is not None] for p in seg['segments']]
            goal=q['plans'][name]
            j1=min(N-1,k)
            mov=[float(err(v-z).max()),float(err(w-z).max()) if len(w) else 0]
            g=cmd[t:k,a,9]
            item[name]=dict(paths=active,update=j['update'][a],age=None if not goal else j['decision']-int(goal.split('_')[-1]),
                xy=uv[[t,j1],a].round(3).tolist(),mm=[*np.round(mov,1).tolist(),round(float(err(w-v[:len(w)]).mean()),1) if len(w) else None],
                grip=np.round([obs[t,a,9],obs[j1,a,9],g.min(),g.max()],2).tolist())
        blocks.append(item)
    return dict(task=res['task'],instruction=scene['instruction'],executed=N,limit=res['limit'],
        outcome='SUCCESS' if res['success'] else ('TIMEOUT' if N==res['limit'] else 'NATIVE_FAILURE'),blocks=blocks)
def images(res):
    vids=res['videos']
    # Sample the same time in every view. Preserve time labels on the last frame.
    ticks=sorted(set([*np.linspace(0,len(range(0,res['steps'],32))-1,min(res['chunks'],11)).round().astype(int)*32,res['frames']-1]))
    streams=[cv2.VideoCapture(v['path']) for v in vids];selected=[]
    try:
        for i in range(res['frames']):
            assert all(v.grab() for v in streams)
            if i not in ticks:continue
            h,l,r=[v.retrieve()[1] for v in streams]
            tile=np.vstack([cv2.resize(h,(384,288)),np.hstack([cv2.resize(a,(192,144)) for a in (l,r)])])
            label='b%d   t %d'%(min(i//32,res['chunks']-1),i)
            cv2.rectangle(tile,(0,0),(165,26),(10,11,22),-1)
            cv2.putText(tile,label,(7,19),0,.56,(255,255,255),1,cv2.LINE_AA)
            selected.append(tile)
    finally:
        for x in streams:x.release()
    while len(selected)%4:selected.append(np.zeros_like(selected[0]))
    pic=np.vstack([np.hstack(selected[i:i+4]) for i in range(0,len(selected),4)])
    ok,b=cv2.imencode('.jpg',pic,[cv2.IMWRITE_JPEG_QUALITY,87]);assert ok
    return b.tobytes()
