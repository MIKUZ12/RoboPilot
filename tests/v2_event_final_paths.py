"""Dense Operation path audit, bounded cleanup and replayable sketch augmentation."""
import numpy as np
from scipy.interpolate import CubicSpline

from wan_v2_event_contract import MIN_UV, MAX_UV, condition_path, in_bounds


def norm(a):
    return np.linalg.norm(a, axis=-1)


def intersections(path):
    a, v = path[:-1], np.diff(path, axis=0)
    d = a[None] - a[:, None]
    cross = lambda x, y: x[..., 0]*y[..., 1] - x[..., 1]*y[..., 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        det = cross(v[:, None], v[None])
        t, u = cross(d, v[None])/det, cross(d, v[:, None])/det
    interior = (t > 1e-6) & (t < 1-1e-6) & (u > 1e-6) & (u < 1-1e-6)
    return np.argwhere(np.triu(interior, 2))


def folds(path, minimum=.25):
    v = np.diff(path, axis=0)
    lengths = norm(v)
    return np.flatnonzero((lengths[1:] >= minimum) & (lengths[:-1] >= minimum) &
                          ((v[1:]*v[:-1]).sum(-1) < -.5*lengths[1:]*lengths[:-1]))+1


def local_revisits(path):
    """Count spatial returns the proper-crossing test misses, including tangencies."""
    if len(path)<7 or not np.isfinite(path).all():
        return 0
    segment=norm(np.diff(path,axis=0))
    arc=np.r_[0,np.cumsum(segment)]
    # Report the first bounded return at each separated start, with a real excursion.
    count=0
    i=0
    while i+6<len(path):
        stop=min(i+21,len(path))
        distance=norm(path[i+6:stop]-path[i])
        proofs=np.flatnonzero((distance<=.8)&(arc[i+6:stop]-arc[i]>=2.5))
        if len(proofs) and norm(path[i:i+proofs[0]+7]-path[i]).max()>=1.25:
            count+=1
            i+=int(proofs[0])+6
        else:
            i+=1
    return count


def geometry(uv, xyz, held, touched, width, protected, retry):
    crosses, turns = intersections(uv), folds(uv)
    classes, crossings = {}, []
    options = []
    for a,b in crosses:
        stop = b+1
        sl = slice(a,stop+1)
        size = float(norm(np.ptp(uv[sl],axis=0)))
        span = float(norm(np.ptp(xyz[sl],axis=0))*1000)
        dz = float(np.ptp(xyz[sl,2])*1000)
        state_change = (np.any(held[sl]!=held[a]) or np.any(touched[sl]!=touched[a]) or np.ptp(width[sl])>=.002)
        if retry:
            label = 'B_retry'
        elif dz >= 3 or span >= 12 or state_change:
            label = 'C_3d_or_interaction'
        elif size <= 6 and stop-a <= 12 and not protected[sl].any():
            label = 'A_small_correction'
            options.append((int(a),int(stop)))
        else:
            label = 'ambiguous'
        classes[label] = classes.get(label,0)+1
        crossings.append(dict(i=int(a),j=int(b),classification=label,size_px=size,xyz_extent_mm=span,
                              height_extent_mm=dz,grip_or_contact_change=bool(state_change),
                              directions_uv=np.diff(uv,axis=0)[[a,b]].tolist()))
    for t in turns:
        a,b=int(t-1),int(t+1)
        sl=slice(a,b+1)
        if (not retry and not protected[sl].any() and norm(np.ptp(uv[sl],axis=0))<=6
                and norm(np.ptp(xyz[sl],axis=0))<.012 and np.ptp(xyz[sl,2])<.003
                and not np.any(held[sl]!=held[a]) and not np.any(touched[sl]!=touched[a])
                and np.ptp(width[sl])<.002):
            options.append((a,b))
        else:
            classes['B_retry' if retry else 'D_protected_turn'] = classes.get('B_retry' if retry else 'D_protected_turn',0)+1
    audit=dict(self_intersections=len(crosses),folds=len(turns),classes=classes,crossings=crossings,
               ambiguous_path='ambiguous' in classes,length_px=float(norm(np.diff(uv,axis=0)).sum()))
    return audit, sorted(set(options),key=lambda ab:(ab[1]-ab[0],ab[0]))


def protect(uv, xyz, actions, arm_to_obj, events, s, e, kind, hold):
    n=len(uv)
    critical=np.zeros(n,bool)
    for ev in events:
        if ev['event'] in {'CLOSE_START','OPEN_START','RESET_OPEN_COMPLETE','GRASP_COMPLETE',
                           'RELEASE_COMPLETE','GOAL_COMPLETE_HELD'} and s<=ev['t']<=e:
            t=ev['t']-s
            critical[max(0,t-3):min(n,t+4)]=True
    if kind in {'PICK','RECOVERY'}:
        critical |= ~hold & (arm_to_obj<=.06)
    critical[[0,-1]]=True
    dz=np.diff(xyz[:,2])
    lift=np.abs(xyz[:,2]-xyz[0,2])
    if hold[0]:
        critical |= (lift<.02) & np.r_[np.abs(dz)>=.001,False]
    v=np.diff(xyz,axis=0)
    turns=np.sum(v[1:]*v[:-1],axis=1) < -.5*norm(v[1:])*norm(v[:-1])
    turning=np.flatnonzero(turns & (norm(v[:-1])>=.003) & (norm(v[1:])>=.003))+1
    critical[turning]=True
    ceiling=np.full(n,6. if hold.any() or kind=='MOVE' else 3.)
    if kind=='PLACE':
        # Contact/align protection includes the descent within five centimetres of opening pose.
        for ev in events:
            if ev['event']=='OPEN_START' and s<=ev['t']<=e:
                close=norm(xyz-xyz[ev['t']-s])<=.05
                ceiling[close]=2.
                critical |= close & np.r_[dz < -.001,False]
    ceiling[critical]=0
    if kind in {'PICK','RECOVERY'}:
        bands=np.flatnonzero(critical)
        ceiling=np.minimum(ceiling,np.minimum(np.abs(np.arange(n)[:,None]-bands[None,:]).min(axis=1),3))
    return critical,ceiling


def key_pairs(path):
    return set(map(tuple,intersections(path)))


def sanitize(raw, options, protected, eps):
    current = raw.copy()
    crossing = key_pairs(raw)
    fold = set(folds(raw))
    accepted, rejected = [], {}
    for a,b in options:
        if protected[a:b+1].any() or any(a<r and l<b for l,r in accepted):
            rejected['protected_or_overlapping'] = rejected.get('protected_or_overlapping',0)+1
            continue
        d = raw[b]-raw[a]
        length = norm(d)
        if length < .25:
            rejected['weak_direction'] = rejected.get('weak_direction',0)+1
            continue
        lam=((raw[a:b+1]-raw[a])@d)/(length**2)
        ordered=np.clip(np.maximum.accumulate(lam),0,1)
        fixed=raw[a]+ordered[:,None]*d
        if norm(fixed-raw[a:b+1]).max()>eps:
            rejected['deviation'] = rejected.get('deviation',0)+1
            continue
        candidate=current.copy()
        candidate[a:b+1]=fixed
        cp,fp=key_pairs(candidate),set(folds(candidate))
        if cp-crossing or fp-fold or (cp==crossing and fp==fold):
            rejected['new_or_no_removed_structure']=rejected.get('new_or_no_removed_structure',0)+1
            continue
        accepted.append((a,b))
        current,crossing,fold=candidate,cp,fp
    assert np.array_equal(current[protected],raw[protected]) and in_bounds(current).all()
    summary=dict(limit_px=eps,peak_px=float(norm(current-raw).max()),intervals=accepted,
                 removed_crossings=len(intersections(raw))-len(crossing),removed_folds=len(folds(raw))-len(fold),
                 rejected=rejected,protected_points=int(protected.sum()))
    return current, summary


def augment(base, limits, seed, amplitude, base_sampled=None):
    sampled=condition_path(base) if base_sampled is None else base_sampled
    d=np.r_[0,np.cumsum(norm(np.diff(base,axis=0)))]
    if d[-1]<1 or not limits.max():
        return base.copy(),sampled,dict(status='fallback',reason='short_or_protected',peak_px=0.,model_peak_px=0.)
    s=d/d[-1]
    rng=np.random.default_rng(seed)
    field=CubicSpline(np.linspace(0,1,5),np.r_[0.,rng.uniform(-1,1,3),0.],bc_type='clamped')(s)
    field/=max(1.,float(np.abs(field).max()))
    tangent=np.gradient(base,axis=0)
    tangent/=np.maximum(norm(tangent)[:,None],1e-9)
    normal=tangent[:,[1,0]]*[-1,1]
    clearance=np.minimum(base-MIN_UV,MAX_UV-base).min(-1)
    permitted=np.minimum(np.minimum(limits,amplitude),np.maximum(0,clearance)*.8)
    anchors=np.flatnonzero(limits==0)
    if len(anchors):
        dist=np.min(np.abs(d[:,None]-d[None,anchors]),axis=1)
        permitted*=np.sin(np.pi/2*np.minimum(dist/4.,1.))**2
    offset=field[:,None]*normal*permitted[:,None]
    original_cross=set(map(tuple,intersections(base)))
    original_sample_cross=len(intersections(sampled[:,:2]*127))
    original_fold=set(folds(base))
    delta=np.diff(base,axis=0)
    failures=[]
    for scale in (1.,.5,.25):
        p=base+scale*offset
        feat=condition_path(p) if in_bounds(p).all() else None
        if feat is None or not in_bounds(feat[:,:2]*127).all():
            failures.append('bounds'); continue
        if ((delta*np.diff(p,axis=0)).sum(-1)<-1e-9).any():
            failures.append('reversed_segment'); continue
        if (key_pairs(p)!=original_cross or set(folds(p))-original_fold
                or len(intersections(feat[:,:2]*127))>original_sample_cross
                or len(folds(feat[:,:2]*127))>len(folds(sampled[:,:2]*127))):
            failures.append('changed_path_topology'); continue
        peak=float(norm(p-base).max())
        token_peak=float(norm((feat[:,:2]-sampled[:,:2])*127).max())
        if peak>amplitude+1e-6 or token_peak>amplitude+1e-6:
            failures.append('deviation_after_arclength_resampling')
            continue
        if peak < .05 or (amplitude == 6 and peak < 3.):
            failures.append('insufficient_medium_clearance' if amplitude == 6 else 'no_space')
            break
        assert np.array_equal(p[[0,-1]],base[[0,-1]]) and np.array_equal(p[limits==0],base[limits==0])
        return p, feat, dict(status='pass' if scale==1 else 'reduced',reason=';'.join(failures),peak_px=peak,
                             model_peak_px=token_peak)
    return base.copy(),sampled,dict(status='fallback',reason=';'.join(failures),peak_px=0.,model_peak_px=0.)


def tokens(path):
    result=condition_path(path)
    uv=result[:,:2]*127
    # Float32 edge rounding must not change which physical point is on the boundary.
    uv[[0,-1]]=path[[0,-1]]
    return dict(uv=uv.tolist(),features=condition_path(uv,spatial_samples=True).tolist())
