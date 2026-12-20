def motion(observed,requested,gripper,planned_grip,notes,active):
    """All quantities are in world meters until conversion. No threshold is used to force a decision."""
    import numpy as np
    a=np.asarray(observed,dtype=float);c=np.asarray(requested,dtype=float)
    grip=np.asarray(gripper,dtype=float);w=np.asarray(planned_grip,dtype=float)
    n=len(c)
    assert n in (1,32)
    assert a.shape==(n+1,2,3) and c.shape==(n,2,3) and grip.shape==(n+1,2) and w.shape==(n,2)
    assert all(np.isfinite(v).all() for v in [a,c,grip,w])
    norm=lambda x:np.linalg.norm(x,axis=-1)*1000
    motion=np.stack((norm(c-a[0]).max(0),norm(a[1:]-a[0]).max(0),norm(c-a[1:]).mean(0)),axis=1)
    report={}
    for i,name in enumerate(('left','right')):
        report[name]=dict(mm=motion[i].round(1).tolist(),observed_open=grip[[0,-1],i].round(2).tolist(),
            command_open_range=np.array([w[:,i].min(),w[:,i].max()]).round(2).tolist(),active=active[name],fallback=notes.get(name))
    return report
def dojo_motion(history,command,last_input):
    import numpy as np
    obs=np.asarray(history,dtype=float).reshape(-1,2,10)
    cmd=np.asarray(command,dtype=float).reshape(-1,2,10)
    def pos(x):return x[...,[1,0,2]]*[-1,1,1]
    active={}
    for i,a in enumerate(('left','right')):
        seg=last_input['segments'][i]
        active[a]=[dict(kind=p['entity'],from_to=((np.asarray(p['path'])[[0,-1]]+.5)/[320,384]).round(3).tolist(),reference=p.get('reference') is not None)for p in seg['segments']]if seg else []
    return motion(pos(obs),pos(cmd),obs[:,:,9],cmd[:,:,9],last_input['fallbacks'],active)
