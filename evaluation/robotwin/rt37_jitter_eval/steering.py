"""Last executed block only, from public observations and issued commands."""
def motion(observed,requested,gripper,planned_grip,notes,active):
    """All quantities are in world meters until conversion. No threshold is used to force a decision."""
    import numpy as np
    a=np.asarray(observed,dtype=float);c=np.asarray(requested,dtype=float)
    grip=np.asarray(gripper,dtype=float);w=np.asarray(planned_grip,dtype=float)
    assert a.shape==(33,2,3) and c.shape==(32,2,3) and grip.shape==(33,2) and w.shape==(32,2)
    assert all(np.isfinite(v).all() for v in [a,c,grip,w])
    norm=lambda x:np.linalg.norm(x,axis=-1)*1000
    motion=np.stack((norm(c-a[0]).max(0),norm(a[1:]-a[0]).max(0),norm(c-a[1:]).mean(0)),axis=1)
    report={}
    for i,name in enumerate(('left','right')):
        report[name]=dict(mm=motion[i].round(1).tolist(),observed_open=grip[[0,-1],i].round(2).tolist(),
            command_open_range=np.array([w[:,i].min(),w[:,i].max()]).round(2).tolist(),active=active[name],fallback=notes.get(name))
    return report
def approach(frame_xy,active,arm):
    """Public head projection, in 320x240 pixels. Never interpret OBJECT motion as jaw motion."""
    import numpy as np
    points=np.asarray(frame_xy,dtype=float)
    assert len(points)>0 and points.shape[1:]==(2,)
    eef=[z for z in active[arm]['entities'] if z['kind']=='EEF']
    if not eef or not np.isfinite(points).all() or ((points<-.5)|(points>1.5)).any():return None
    end=np.asarray(eef[-1]['points'][-1],dtype=float)
    delta=(points-end)*[320.,240.]
    dist=np.linalg.norm(delta,axis=1)
    j=int(np.argmin(dist))
    return dict(end=end.round(4).tolist(),gap_px=dist[[0,j,-1]].round(1).tolist(),
                jaw_minus_end_px=delta[j].round(1).tolist(),nearest_step=j)
def with_image(report,head_xy,prev):
    import numpy as np
    xy=np.asarray(head_xy,dtype=float)
    assert xy.shape==(33,2,2)
    for k,arm in enumerate(('left','right')):
        info=approach(xy[:,k,:],prev['active'],arm)
        if info is not None:report[arm]['approach']=info
    return report
def twin_motion(states,command,prev,head_xy):
    import numpy as np
    from rt37_jitter_eval.evidence import jaw
    states=np.asarray(states,dtype=float).reshape(33,16)
    cmd=np.asarray(command,dtype=float).reshape(32,16)
    result=motion(jaw(states),jaw(cmd),states[:,[7,15]],cmd[:,[7,15]],prev['fallbacks'],
            {a:[e['kind'] for e in prev['active'][a]['entities']]for a in ('left','right')})
    return with_image(result,head_xy,prev)
