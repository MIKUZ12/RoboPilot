"""Build per-arm ordered paths. Source readers are read-only, including all V3.4 deltas."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
V34=HERE.parent/'robopilot_v3_4_data'
if str(V34) not in sys.path:
    sys.path.insert(0,str(V34))
from unified import Plans,line,suffix,config
from shared import A,arms,save,load,atomic_npz,cv2,np,pd,path,norm,runs,yaml
from collections import Counter
from functools import lru_cache
from tracking import readmask

OUT=HERE/'annotations'
INDEX=HERE/'manifests'
REPORT=HERE/'reports'
OLD=V34/'manifests'
CFG=yaml.safe_load((HERE/'configs/entity.yaml').read_text())
M=CFG['motion']
H=CFG['anchors']
def gap_candidates(lo,hi,xy,xyz,g,pv,counts):
    """Return independently delimited in-view TCP moves. No cutting at projection gaps."""
    if hi<lo:return
    speed=norm(np.diff(xyz,axis=0))
    closed=g<M['grip_threshold']
    # Physical changes in grasp and sustained stops define complete motion units.
    edges=[lo]+(lo+1+np.flatnonzero(closed[lo+1:hi+1]!=closed[lo:hi])).tolist()+[hi+1]
    for first,nxt in zip(edges,edges[1:]):
        stops=[(first+i,first+j+1) for i,j in runs(speed[first:nxt-1]<=M['step_m']) if j-i+1>=M['rest_steps']]
        firsts=[first]+[v for _,v in stops]
        ends=[u for u,_ in stops]+[nxt-1]
        for l,h in zip(firsts,ends):
            if h-l+1<M['min_frames']:
                counts['short_or_stationary']+=1;continue
            if not pv[l:h+1].all() or not np.isfinite(xy[l:h+1]).all() or not np.isfinite(xyz[l:h+1]).all() or not np.isfinite(g[l:h+1]).all():
                counts['projection_invalid']+=1;continue
            if speed[l:h].max()>=M['max_step_m']:
                counts['discontinuous_tcp']+=1;continue
            if norm(xyz[l:h+1]-xyz[l]).max()<M['min_span_m'] or norm(xy[l:h+1]-xy[l]).max()<M['min_span_px']:
                counts['low_spatial_extent']+=1;continue
            if h==len(xyz)-1 and speed[h-1]>M['step_m']:
                counts['unfinished_terminal_motion']+=1;continue
            # Episode edges, stops, real grip changes, or adjacency to a known motion.
            yield l,h,'gripped_motion' if closed[l] else 'free_motion'

def construct(uid):
    sc=Plans(uid)
    n=sc.n
    with np.load(A/uid/'eef_tracks.npz') as f:
        xyz={a:f[a+'_tcp_3d'] for a in arms}
    geom={};static={};schedule={};summary=Counter()
    for ai,a in enumerate(arms):
        tcp=xyz[a];xy=sc.z[a+'_canvas'];g=sc.z[a+'_gripper'];pv=sc.z[a+'_projection_valid']
        evs=[dict(e) for e in sc.schedule[a]]
        units=[]
        def atom(l,h,typ,source,ref=None,old=None,tag=None):
            assert 0<=l<=h<n
            return dict(lo=l,hi=h,entity=typ,source=source,reference=ref,old=old,key=tag)
        def unit(l,h,until,ss,conf,unc):
            assert ss and ss[0]['lo']==l and ss[-1]['hi']==h
            return dict(issue=l,finish=h,until=until,parts=ss,confidence=float(conf),uncertain=bool(unc))
        # Continuous travel between two verified object interactions is one TCP path.
        for x,y in zip(evs,evs[1:]):
            if x['type']!='A' or y['type']!='A':continue
            l=x['end']+1;h=y['start']-1
            if h-l+1<M['min_frames'] or y['issue']-x['post_end']-1>M['connector_gap']:continue
            if not pv[l:h+1].all() or norm(np.diff(tcp[l:h+1],axis=0)).max()>=M['max_step_m']:continue
            if norm(xy[l:h+1]-xy[l]).max()<M['min_span_px']:continue
            if any(j-i+1>=M['rest_steps'] for i,j in runs(norm(np.diff(tcp[l:h+1],axis=0))<=M['step_m'])):continue
            if any(j-i+1>=3 and i>0 and j<h-l for i,j in runs(g[l:h+1]<M['grip_threshold'])):continue
            rf=sc.refs[y['effect_id']]['reference_frame']
            if rf<=l:
                x['post_end']=x['until']=x['end'];y['issue']=l;y['link_pre']=True
            else:
                x['post_end']=x['until']=h;y['issue']=h+1;x['link_post']=True
            summary['joined_connector']+=1
        def add_gap(l,h):
            for s,b,kind in gap_candidates(l,h,xy,tcp,g,pv,summary):
                units.append(unit(s,b,b,[atom(s,b,'EEF',kind)],.72,True))
        cursor=0
        for e in evs:
            l,s,b,h,v=(e[k] for k in ['issue','start','end','post_end','until'])
            assert cursor<=l<=s<=b<=h<=v<n
            add_gap(cursor,l-1)
            pid=e['plan_id'];ref=sc.plans[pid]['effect_ref'];seq=[]
            if ref:assert sc.refs[ref]['reference_frame']<=l
            if e['type']=='A':
                if l<s:seq.append(atom(l,s-1,'EEF','connector' if e.get('link_pre') else 'approach'))
                seq.append(atom(s,b,'OBJECT',e['source'],ref,pid,'object'))
                if h>b:seq.append(atom(b+1,h,'EEF','connector' if e.get('link_post') else 'withdrawal'))
            else:
                seq.append(atom(l,h,'EEF',e['kind'],ref,pid,'eef'))
            units.append(unit(l,h,v,seq,e['confidence'],e['boundary_uncertain']))
            cursor=v+1
        add_gap(cursor,n-1)
        # Plans extend over consecutive, already referenceable motions. Split at a
        # pause, a gap, or a newly observed reference. No t+32 based plan slicing.
        plans=[]
        for u in units:
            join=False
            if plans:
                p=plans[-1];assert p['until']<u['issue']
                ready=all(s['reference'] is None or sc.refs[s['reference']]['reference_frame']<=p['issue'] for s in u['parts'])
                contiguous=(p['finish']+1==u['issue'] and norm(tcp[u['issue']]-tcp[p['finish']])<M['max_step_m'])
                join=ready and contiguous
                if contiguous and not ready:summary['split_late_reference']+=1
            if join:
                tail,head=p['parts'][-1],u['parts'][0]
                travel={'approach','withdrawal','free_motion','connector'}
                if tail['source'] in travel and head['source'] in travel and max(g[tail['hi']],g[head['lo']])>=M['grip_threshold']:
                    tail['hi']=head['hi'];tail['source']='connector'
                    p['parts'].extend(u['parts'][1:]);summary['joined_tcp']+=1
                else:
                    p['parts'].extend(u['parts'])
                p['until']=u['until'];p['finish']=u['finish']
                p['confidence']=min(p['confidence'],u['confidence']);p['uncertain']|=u['uncertain']
            else:plans.append(u)
        for j,p in enumerate(plans):
            pid=f'{a}_{j}';segments=[];times=[]
            for k,s in enumerate(p['parts']):
                l,h=s['lo'],s['hi'];old=s['old'];key=s['key'];ref=s['reference']
                if old:
                    pre=old+'_'+key+'_'
                    pm={name:sc.pm[pre+name] for name in ('start','dense','indices','valid','progress','arc')}
                    points=sc.plans[old][key+'_path']
                else:
                    assert pv[l:h+1].all()
                    points,pm=path(xy[l:h+1],l,pv[l:h+1])
                assert len(points) and np.isfinite(points).all() and np.isfinite(pm['dense']).all()
                assert int(pm['start'])<=l<=h<int(pm['start'])+len(pm['dense'])
                assert np.all(np.diff(pm['arc'])>=0) and len(points)==len(pm['indices'])
                if ref:
                    r=sc.refs[ref];assert r['reference_frame']<=p['issue'] and r['reference_mask']
                # Equal effect IDs share a single dense object path across arms.
                sid='obj_'+ref if s['entity']=='OBJECT' else f'{pid}_{k}'
                for name,val in pm.items():
                    attr=sid+'_curve_'+name
                    if attr in geom:assert np.array_equal(geom[attr],val)
                    else:geom[attr]=val
                segments.append(dict(entity=s['entity'],reference=ref,path=points))
                times.append(dict(lo=l,hi=h,sid=sid,source=s['source'],parent=old))
            static[pid]=dict(arm=a,segments=segments)
            schedule[pid]=dict(arm=a,**{k:v for k,v in p.items() if k!='parts'},times=times)
    d=OUT/uid;d.mkdir(exist_ok=True)
    # Combine adjacent plans only if a true issue-time reference has been recovered.
    # Keep all timing in schedule.json; conditions contain only path order and identity.
    if (d/'early.json').exists():
        for r in load(d/'early.json'):
            if r['reason']!='accepted':continue
            first,second=r['first'],r['second']
            if first not in schedule or second not in schedule:continue
            original,next_plan=schedule[first],schedule[second]
            assert original['issue']==r['issue'] and original['finish']+1==next_plan['issue']
            assert original['arm']==next_plan['arm']
            assert r['ref'] in [k['reference'] for k in static[second]['segments'] if k['entity']=='OBJECT']
            assert (d/r['file']).is_file()
            if norm(xyz[r['arm']][next_plan['issue']]-xyz[r['arm']][original['finish']])>=M['max_step_m']:continue
            original['early']={r['ref']:r['file']}
            original['times'].extend(next_plan['times'])
            original.update(finish=next_plan['finish'],until=next_plan['until'],uncertain=True,
                            confidence=min(original['confidence'],next_plan['confidence'],r['score']))
            static[first]['segments'].extend(static[second]['segments'])
            del static[second],schedule[second]
            summary['multiple_objects']+=1
    save(d/'conditions.json',static);atomic_npz(d/'progress.npz',**geom)
    save(d/'schedule.json',schedule);save(d/'exclusions.json',summary)
    return static,schedule,summary

class Sequence:
    """Only spatial conditions are exposed by inputs(). Time maps stay within supervision."""
    def __init__(self,uid):
        self.uid=uid;d=OUT/uid
        self.static=load(d/'conditions.json');self.schedule=load(d/'schedule.json')
        with np.load(d/'progress.npz') as f:self.pm=dict(f)
        self.base=A/uid;self.refs=load(self.base/'object_references.json')
        with np.load(self.base/'eef_tracks.npz') as f:
            self.xy={a:f[a+'_canvas'] for a in arms}
            self.pv={a:f[a+'_projection_valid'] for a in arms}
        self.n=len(self.xy['left']);self.patch={}
        # Opaque episode-local equality labels never depend on the other arm's active plan.
        rng=np.random.default_rng(np.frombuffer(uid.encode(),dtype='uint8').tolist())
        self.labels=dict(zip(self.refs,rng.permutation(len(self.refs))+1))
        for p in self.schedule.values():
            for t in p['times']:
                if t['source']=='repair':
                    ef=t['sid'][4:]
                    with np.load(V34/'repairs'/uid/(ef+'.npz')) as z:
                        for name in z.files:
                            if name.startswith('frame_'):self.patch[ef,int(name[6:])]=z[name]
    def mask(self,ef,t):
        if (ef,t) in self.patch:
            return cv2.imdecode(self.patch[ef,t],0)
        r=self.refs[ef]
        return readmask(self.base/r['reference_mask'],t-r['reference_frame'])
    def length(self,ids):
        return max([1]+[len(self.static[i]['segments']) for i in ids if i])
    def inputs(self,ids):
        length=self.length(ids)
        types=np.zeros((2,length),np.int64)
        plans=np.zeros((2,length,48,40),'f')
        refs=np.zeros((2,length,256,320),'f')
        labels=np.zeros((2,length),np.int64)
        max_points=max([1]+[len(s['path']) for pid in ids if pid for s in self.static[pid]['segments']])
        paths=np.zeros((2,length,max_points,2),'f');point_ok=np.zeros((2,length,max_points),bool)
        for i,pid in enumerate(ids):
            if not pid:continue
            assert self.static[pid]['arm']==arms[i]
            for j,s in enumerate(self.static[pid]['segments']):
                types[i,j]=1 if s['entity']=='EEF' else 2
                plans[i,j,:32]=line(s['path'])
                paths[i,j,:len(s['path'])]=s['path'];point_ok[i,j,:len(s['path'])]=True
                ef=s['reference']
                if ef:
                    file=self.schedule[pid].get('early',{}).get(ef)
                    if file:
                        m=cv2.imread(str(OUT/self.uid/file),0)
                    else:
                        rf=self.refs[ef]['reference_frame']
                        assert rf<=self.schedule[pid]['issue']
                        m=self.mask(ef,rf)
                    assert m is not None and m.any()
                    refs[i,j]=cv2.resize(m.astype('f')/255,(320,256),interpolation=cv2.INTER_AREA)
                    labels[i,j]=self.labels[ef]
        return dict(entity_plans=plans,entity_paths=paths,point_present=point_ok,entity_types=types,entity_present=types>0,plan_present=types.any(1),
                    reference_entities=refs,reference_present=labels>0,reference_ids=labels)
    def gpm(self,ids,t):
        length=self.length(ids)
        # Segment slots stay ordered; the last slot is always the active entity.
        g=np.zeros((2,length+1,48,40),'f');v=np.zeros_like(g,bool)
        if not 0<=t<self.n:return g,v
        for i,pid in enumerate(ids):
            if not pid:continue
            p=self.schedule[pid];a=arms[i]
            assert p['arm']==a and t>=p['issue']
            obj=None;obj_slot=None
            for j,(s,x) in enumerate(zip(self.static[pid]['segments'],p['times'])):
                if t>x['hi']:
                    v[i,j,:32]=True;continue
                if t<x['lo']:
                    pts,known,offset=s['path'],True,0.
                else:
                    if s['entity']=='OBJECT':obj=s['reference'];obj_slot=j
                    pts,known,offset=suffix(dict(plan_id=x['sid'],curve_path=s['path']),self.pm,'curve',t)
                if known:
                    v[i,j,:32]=True;g[i,j,:32]=line(pts,offset=offset)
            if obj:
                if not v[i,obj_slot,0,0]:continue
                m=self.mask(obj,t)
                if m is not None and m.any():
                    v[i,-1,:32]=True
                    g[i,-1,:32]=cv2.resize(m.astype('f')/255,(40,32),interpolation=cv2.INTER_AREA)
            elif self.pv[a][t]:
                v[i,-1,:32]=True
                g[i,-1,:32]=line([self.xy[a][t]],sigma=config['active_sigma'])
        return g,v
    def targets(self,ids,t):
        g,v=zip(*(self.gpm(ids,t+h) for h in H))
        return dict(future_gpm_target=np.stack(g),future_gpm_valid=np.stack(v))
@lru_cache(maxsize=8)
def side(uid):return Sequence(uid)
