"""RoboTwin Cartesian takeover. Use only current public proprio and RGB camera calibration."""
import numpy as np
from scipy.spatial.transform import Rotation
ARMS=('left','right')
JAW_OFFSET=np.array([.12,0.,0.])
def check(condition,reason):
    if not condition:raise ValueError(reason)
def state(pub):
    poses=np.asarray(pub['state'],float).reshape(2,8)
    result=[]
    for row in poses:
        q=Rotation.from_quat(row[[4,5,6,3]])
        result.append((row[:3]+q.apply(JAW_OFFSET),q,float(np.clip(row[-1],0,1))))
    return result
def camera(pub,xyz):
    uvw=pub['K'] @ (pub['E'] @ np.r_[xyz,1.])
    return ((uvw[:2]/max(1e-6,uvw[2])+.5)/[320,240]).round(6).tolist()
def plane(pub,u,v,z):
    check(0<=u<=1 and 0<=v<=1,"head_z requires normalized head image x and y")
    e=np.asarray(pub['E'],dtype=float)
    origin=-e[:,:3].T@e[:,3]
    direction=e[:,:3].T@np.linalg.solve(pub['K'],np.array([u*320-.5,v*240-.5,1.]))
    check(abs(direction[2])>1e-5 and (z-origin[2])/direction[2]>0,'head_z has no visible intersection')
    return origin+direction*((z-origin[2])/direction[2])
def describe(pub):
    return {a:dict(jaw_world_m=x.round(5).tolist(),tool_direction=r.apply([1,0,0]).round(4).tolist(),
                   local_Y=r.apply([0,1,0]).round(4).tolist(),open=round(g,4)) for a,(x,r,g) in zip(ARMS,state(pub))}
def public_packet(pub):
    return {k:np.asarray(pub[k]).tolist() for k in ('state','E','K')}
def waypoint(pub,src,obj):
    if obj is None:return src
    x,q,g=src
    v=np.asarray(obj['xyz'],float)
    check(v.shape==(3,) and np.isfinite(v).all(),'xyz must be 3 finite numbers')
    y={'world_m':lambda:v,'delta_mm':lambda:x+.001*v,'head_z':lambda:plane(pub,*v)}[obj['frame']]()
    check(-.72<=y[0]<=.72 and -.66<=y[1]<=.62 and .68<=y[2]<=1.45,'jaw outside supported tabletop workspace')
    if obj['turn_deg'] is not None:
        w=np.asarray(obj['turn_deg'],float)
        check(w.shape==(3,) and np.linalg.norm(w)<=180.0001,'rotation vector at most 180 degrees')
        q=Rotation.from_rotvec(np.deg2rad(w))*q
    if obj['open'] is not None:g=float(obj['open'])
    check(0<=g<=1,'gripper opening must be in [0,1]')
    return y,q,g
def pose(x,q,g):
    quat=q.as_quat()[[3,0,1,2]]
    return np.r_[x-q.apply(JAW_OFFSET),quat,g]
def compile_program(pub,program):
    check(1<=len(program)<=4,'KEYPOSE requires 1 to 4 steps')
    check(any(p[k] is not None for p in program for k in ARMS),'Specify at least one arm')
    pub={k:np.asarray(pub[k],float) for k in ('state','K','E')}
    cur=state(pub)
    frames=[];schedule=[]
    path={a:[] for a in ARMS}
    for step in program:
        goal=[waypoint(pub,s,step[a]) for a,s in zip(ARMS,cur)]
        n=step['ticks']
        check(type(n)==int and 1<=n<=32,'ticks in [1,32]')
        parts=[]
        for a,(x,q,g),(y,r,h) in zip(ARMS,cur,goal):
            w=(r*q.inv()).as_rotvec()
            n=max(n,int(np.ceil(max(np.linalg.norm(y-x)/.012,np.rad2deg(np.linalg.norm(w))/5,abs(g-h)/.1)-1e-8)))
            parts.append((x,q,g,y-x,w,h-g))
            if step[a] is not None and not path[a]:path[a].append(camera(pub,x))
        schedule.append(dict(start=len(frames),end=len(frames)+n))
        for t in range(1,min(n,32-len(frames))+1):
            f=t/n
            frame=[]
            for a,(x,q,g,d,w,v) in zip(ARMS,parts):
                xyz=x+f*d
                frame.extend(pose(xyz,Rotation.from_rotvec(f*w)*q,g+f*v))
                if step[a] is not None and (t==n or len(frames)==31 or t%5==0):path[a].append(camera(pub,xyz))
            frames.append(frame)
        cur=goal
        if len(frames)>=32:break
    used=len(frames)
    cmd=np.asarray(frames+[frames[-1]]*(32-used),float)
    assert np.isfinite(cmd).all() and cmd.shape==(32,16)
    return cmd,dict(schedule=schedule,planned_steps=len(program),interpolated=used,hold=32-used,projected=path)
def validate(g,idx,receipt,packet):
    check(bool(g['subtask'].strip()),"give a short subtask")
    check(g['route'] in ('WAM','KEYPOSE'),"choose controller")
    check(len(g['targets'])<=2,"at most two boxes")
    for t in g['targets']:
        x,y,w,h=t['box']
        check(0<=x<w<=1 and 0<=y<h<=1,'boxes must be xmin,ymin,xmax,ymax normalized')
    if g['route']=='KEYPOSE':
        check(idx>0,'first decision must be WAM')
        compile_program(packet,g['program'])
        return
    check(g['program']==[],'program must be empty in WAM mode')
    for a in ARMS:
        z=g[a]
        check(z['update'] in ('issue','idle','keep'),'bad arm update')
        if z['update']=='issue':check(z['eef'] or z['carry'],'issue requires eef or carry')
        if z['update']=='keep':check(receipt['active'][a]['entities'],'keep needs an active WAM plan, use issue or idle')
        for k in ('eef','carry'):
            v=z[k]
            if v is not None:check(4<=len(v)<=10 and all(0<=x<=1 and 0<=y<=1 for x,y in v),'bad curve')
