from shared import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
def merge(item):
 r,repairs=item;uid=r['episode_uid'];n=r['episode_length'];d=DEST/uid
 old=A/uid;prior=load(old/'plan_schedule.json');new=load(d/'candidates.json')['events']
 refs=load(old/'object_references.json');base=load(old/'complete_plans.json')
 with np.load(old/'eef_tracks.npz') as f:z=dict(f)
 mapping={};conditions={};events=[];denied=Counter()
 for a in arms:
  locked=prior[a];used=[]
  for oldx in locked:
   pid=oldx['plan_id']
   assert refs[oldx['effect_id']]['reference_frame']<=oldx['issue']
   used.append(dict(oldx,source='v33',type='A',kind='collaborative',reference_present=True,priority=False,path_present=base[pid]['phase_present']))
  tcp=z[a+'_canvas'];g=z[a+'_gripper'];xyz=z[a+'_tcp_3d']
  # Resolve only a verified neighbouring grasp which crosses a legacy connector.
  # Never displace a legacy physical interaction. Recompute its changed path once.
  for u in used:
   l0,h0=u['issue'],u['post_end'];pid=u['plan_id']
   for x in new:
    if x['arm']!=a or x['effect_id']==u['effect_id']:continue
    s,b=x['start'],x['end']
    if any(s<=w['end'] and b>=w['start'] for w in used):continue
    if u['issue']<=b<u['start']:
     u['issue']=min(u['start'],b+2)
    if u['end']<s<=u['until']:
     u['until']=s-1;u['post_end']=min(u['post_end'],s-1)
   if (u['issue'],u['post_end'])!=(l0,h0):
    pl=base[pid];paths=[pl['pre_path'],pl['object_path'],pl['post_path']]
    for j,key,lo,hi in [(0,'pre',u['issue'],u['start']),(2,'post',u['end']+1,u['post_end']+1)]:
     if (j==0 and u['issue']==l0) or (j==2 and u['post_end']==h0):continue
     xy=tcp[lo:hi];pts,pm=path(xy,lo,np.ones(len(xy),bool))
     paths[j]=pts
     if pm:
      for k,val in pm.items():mapping[pid+'_'+key+'_'+k]=val
    u['path_present']=[bool(p) for p in paths];u['boundary_uncertain']=True
    u['adjusted_connector']=True
    conditions[pid]=dict(plan_id=pid,arm=a,type='A',paths=paths,path_present=u['path_present'],reference=u['effect_id'],legacy_delta=True)
  for x in (y for y in new if y['arm']==a):
   s,b,l,h=(x[k] for k in ('start','end','issue','post_end'))
   if any(s<=u['until'] and b>=u['issue'] for u in used):
    denied['covered_or_conflicting_existing_plan']+=1;continue
   # V3.3 owns previously assigned connectors, with no truncation of the physical event.
   for u in used:
    if u['until']<s:l=max(l,u['until']+1)
    if u['issue']>b:h=min(h,u['issue']-1)
   if l>s or h<b or h-l<4:
    denied['connector_conflict']+=1;continue
   if not z[a+'_projection_valid'][l:h+1].all():denied['invalid_projection']+=1;continue
   ef=x['effect_id'];ref=refs.get(ef);hit=repairs.get(ef)
   isA=bool(hit and hit['arm']==a and s==hit['start'] and b==hit['end'] and x['reference_present'])
   pid=f"{a}_{'fix' if isA else 'eef'}_{s}"
   paths=[[],[],[]]
   def put(j,key,xy,start,valid):
    pts,pm=path(xy,start,valid)
    if pm is None:return
    if key=='eef' and x['kind'] in ('press','strike') and s-start not in pm['indices']:
     # The actual bottom of a tap is a mandatory waypoint, even on a straight stroke.
     k=s-start
     pm['dense'][k]=xy[k]
     arc=np.r_[0.,np.cumsum(norm(np.diff(pm['dense'].astype(float),axis=0)))]
     pm.update(indices=np.union1d(pm['indices'],[k]),arc=arc,progress=arc/max(arc[-1],1.e-6))
     pts=pm['dense'][pm['indices']].astype(float).round(4).tolist()
    assert np.isfinite(pm['dense']).all() and np.all(np.diff(pm['arc'])>=0)
    paths[j]=pts
    for k,v in pm.items():mapping[pid+'_'+key+'_'+k]=v
   if isA:
    with np.load(FIX/uid/(ef+'.npz')) as patch:
     valid=patch['mask_validity'];track=patch['representative_track']
    delta=s-ref['reference_frame'];idx=np.arange(delta,delta+b-s+1)
    obj=np.stack([np.interp(idx,np.flatnonzero(valid),v[valid]) for v in track.T],axis=1)
    obj=(obj+.5)*[320/r['camera_shape'][1],256/r['camera_shape'][0]]-.5
    put(0,'pre',tcp[l:s],l,np.ones(s-l,bool))
    put(1,'object',obj,s,valid[idx])
    put(2,'post',tcp[b+1:h+1],b+1,np.ones(h-b,bool))
    x.update(confidence=hit['confidence'],boundary_uncertain=True)
   else:put(0,'eef',tcp[l:h+1],l,np.ones(h-l+1,bool))
   present=[bool(p) for p in paths]
   if not any(present) or (not isA and len(paths[0])<2):denied['no_path']+=1;continue
   if x['reference_present']:assert ref and ref['reference_frame']<=l
   conditions[pid]=dict(plan_id=pid,arm=a,type='A' if isA else 'B',paths=paths,path_present=present,reference=ef if x['reference_present'] else None)
   used.append(dict(x,plan_id=pid,issue=l,until=h,post_end=h,path_present=present,type='A' if isA else 'B',source='repair' if isA else 'recovery'))
  used.sort(key=lambda e:e['issue'])
  for j,u in enumerate(used):
   limit=used[j+1]['issue'] if j+1<len(used) else n
   if u['source']!='v33':
    end=u['post_end']
    for i in range(end+1,limit):
     if norm(xyz[i]-xyz[end])>.01 or abs(g[i]-g[end])>.08 or not z[a+'_projection_valid'][i]:break
     u['until']=i
   assert u['issue']<=u['start']<=u['end']<=u['post_end']<=u['until']<limit
   events.append(u)
 save(d/'conditions.json',conditions);atomic_npz(d/'progress.npz',**mapping)
 save(d/'schedule.json',events);save(d/'merge_exclusions.json',denied)
 return [dict(episode_uid=uid,task_name=r['task_name'],**{k:x.get(k) for k in ['arm','plan_id','type','kind','source','issue','start','end','post_end','until','confidence','boundary_uncertain','reference_present','path_present','effect_id','priority','adjusted_connector']}) for x in events]
if __name__=='__main__':
 import pyarrow as pa
 review=load(OUT/'configs/visual_review.json')
 rec={}
 for v in load(REP/'repair_results.json'):
  if v['reason']=='verified' and review.get(v['uid']+'/'+v['effect'])=='accept':rec.setdefault(v['uid'],{})[v['effect']]=v
 for name in ['episodes.parquet','split_manifest.json','robodojo_normalization_stats.npy']:
  p=MAN/name
  if not p.exists():p.symlink_to(os.path.relpath(M/name,MAN))
 rows=episodes()
 if '--taps' in sys.argv:
  rows=[r for r in rows if r['task_name'] in ('press_by_number','play_Xylophone')]
 with ProcessPoolExecutor(20) as pool:
  inter=[x for seq in pool.map(merge,[(r,rec.get(r['episode_uid'],{})) for r in rows],chunksize=8) for x in seq]
 if '--taps' not in sys.argv:writepq(MAN/'interactions.parquet',inter)
 print(len(rows),len(inter),Counter(x['source'] for x in inter),Counter(x['kind'] for x in inter))
