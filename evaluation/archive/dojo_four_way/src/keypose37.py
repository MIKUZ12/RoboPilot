"""Ordered grasp-centre poses, bounded 32-tick Cartesian stream for the native arx_x5 EEF interface."""
import importlib.util,os,math
from pathlib import Path
import numpy as np
from rules37 import fields,enum,items
p=Path(os.environ['DP'])/'XPolicyLab/policy/GPT_6_Astra_Direct_EEF/pose.py'
spec=importlib.util.spec_from_file_location('arx_pose',p)
arx=importlib.util.module_from_spec(spec);spec.loader.exec_module(arx)
s=.5;c=math.sqrt(.75);f=288.132541
arms=('left','right')
def require(ok,why):
    if not ok:raise ValueError(why)
def project(xyz):
    x,y,z=xyz
    d=s*(y+.41)-c*(z-1.308)
    if d<=1e-4:return [-1.,-1.]
    return [(320+f*x/d)/640,(240-f*(c*(y+.41)+s*(z-1.308))/d)/720]
def on_plane(u,v,z):
    require(0<=u<=1 and 0<=v<=2/3,'head x,y must be in the head panel')
    q=(240-v*720)/f
    d=(1.308-z)/(c-s*q)
    require(d>0,'choose a visible point below camera')
    return np.array([(u*640-320)*d/f,(s+c*q)*d-.41,z])
def snapshot(raw):
    out={}
    for arm in arms:
        pose=np.asarray(raw[arm+'_ee_pose'],float).reshape(7)
        grasp=arx.pose_to_values(pose)
        xyz=np.array([grasp[k] for k in 'xyz'])
        grip=float(np.asarray(raw[arm+'_ee_joint_state']).reshape(-1)[0])
        require(np.isfinite(grip) and abs(np.linalg.norm(pose[3:])-1)<.02,'invalid public proprio')
        out[arm]=(xyz,arx.quat_normalize(pose[3:]),float(np.clip(grip,0.,1.)))
    return out
def describe(arms_state):
    return {arm:dict(world_m=x.round(4).tolist(),head_uv=np.round(project(x),4).tolist(),
        pry_deg=np.round(arx.quat_to_angles(q),1).tolist(),open=round(g,3)) for arm,(x,q,g) in arms_state.items()}
def form():
    def triple():return items(dict(type='number'),3,3)
    change=fields(frame=enum('world_m','head_z','delta_mm'),xyz=triple(),
        pry_deg=dict(anyOf=[dict(type='null'),triple()]),open=dict(anyOf=[dict(type='null'),dict(type='number',minimum=0,maximum=1)]))
    move=dict(anyOf=[dict(type='null'),change])
    return items(fields(ticks=dict(type='integer',minimum=1,maximum=32),left=move,right=move),0,4)
def waypoint(a,origin,goal):
    x,q,g=origin
    if goal is None:return origin
    v=np.asarray(goal['xyz'],float).reshape(3)
    require(np.isfinite(v).all(),'finite grasp target required')
    x={'world_m':lambda:v,'delta_mm':lambda:x+.001*v,'head_z':lambda:on_plane(*v)}[goal['frame']]()
    require(.756<=x[2]<=1.4 and np.max(np.abs(x-arx.ARM_BASE_ORIGIN[a]))<=.8 and np.linalg.norm(x-arx.ARM_BASE_ORIGIN[a])<=.82,
        'grasp target out of workspace. Use z in metres between .756 and 1.40 and stay close to this arm')
    if goal['pry_deg'] is not None:
        v=np.asarray(goal['pry_deg'],float)
        require(np.isfinite(v).all() and np.max(np.abs(v))<=180,'orientation degrees in -180..180')
        q=arx.angles_to_quat(*v)
    if goal['open'] is not None:g=float(goal['open'])
    require(0<=g<=1,'0 closed 1 open')
    return x,q,g
def angle(q,r):
    return math.acos(float(np.clip(abs(np.dot(q,r)),0,1)))
def interp(src,dst,t):
    x,q,g=src;y,r,h=dst
    theta=angle(q,r)
    if np.dot(q,r)<0:r=-r
    quat=arx.quat_normalize((1-t)*q+t*r) if theta<1e-5 else (np.sin((1-t)*theta)*q+np.sin(t*theta)*r)/np.sin(theta)
    return x+(y-x)*t,quat,g+(h-g)*t
def steps(src,dst):
    x,q,g=src;y,r,h=dst
    return math.ceil(max(np.linalg.norm(x-y)/.012,math.degrees(2*angle(q,r))/5.,abs(g-h)/.1))
def native(frame):
    out={}
    for a,(x,q,g) in frame.items():
        out[a+'_ee_pose']=np.r_[x-arx.GRASP_POINT_OFFSET_M*arx.tool_axis(q),q].astype('f')
        out[a+'_ee_joint_state']=np.array([g],dtype='f')
    return out
def compile_program(state,program):
    require(1<=len(program)<=4,'KEYPOSE needs 1..4 ordered poses')
    require(any(m[a] for m in program for a in arms),'target at least one arm')
    current=state;frames=[];schedule=[]
    for row in program:
        target={a:waypoint(a,current[a],row[a]) for a in arms}
        n=max(int(row['ticks']),1,*(steps(current[a],target[a]) for a in arms))
        schedule.append(dict(end=len(frames)+n,duration=n,goal=describe(target)))
        for i in range(1,n+1):
            frames.append({a:interp(current[a],target[a],i/n) for a in arms})
        current=target
    total=len(frames)
    frames=(frames+[frames[-1]]*32)[:32]
    uv={a:[project(z[a][0]) for z in [state]+frames] for a in arms}
    paths=[dict(arm=a,segments=[dict(entity='KEYPOSE',reference=None,path=(np.array(uv[a])*[320,384]-.5).round(4).tolist())])
            if any(row[a] for row in program) else None for a in arms]
    return [native(z) for z in frames],dict(schedule=schedule,planned_ticks=total,truncated=total>32,hold_ticks=max(0,32-total),
        reached_command=describe(frames[-1])),paths
