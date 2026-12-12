"""One physical cycle per arm. No object centre or window end is used as a control point."""
from shared import *
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
P=cfg['recovery']
def rotation_degrees(rot,start,end):
 return np.rad2deg((rot[start].inv()*rot[start:end+1]).magnitude())
def qualify(e,task,z,rot,src,sub,cycs):
 a=e['arm'];l,s,b,h=[int(e[k]) for k in ['lo','close','end','hi']]
 x=z[a+'_tcp_3d'];y=z[a+'_canvas'];g=z[a+'_gripper'];n=len(x)
 ef=e['effect'] if isinstance(e['effect'],str) else ''
 tag=src.get(ef);other=arms[1-arms.index(a)]
 obs=bool(e['observed']) if pd.notna(e['observed']) else False
 if not (0<=l<=s<=b<=h<n):return 'invalid_order'
 if not z[a+'_projection_valid'][l:h+1].all() or not np.isfinite(x[l:h+1]).all() or norm(np.diff(x[l:h+1],axis=0)).max(initial=0)>=.08:return 'projection_or_discontinuity'
 span=float(norm(y[l:h+1]-y[l]).max())
 kind='grasp';confidence=.9 if e['strong'] else .76
 if task in ['press_by_number','play_Xylophone']:
  if e['reason']!='tap_candidate':return 'tool_grasp_not_strike'
  if not (l+2<=s<=h-2):return 'tap_end_unseen'
  # A single dip from one local high point to the following high point.
  left=int(np.argmax(x[l:s,2]))+l;right=int(np.argmax(x[s+1:h+1,2]))+s+1
  if min(x[left,2],x[right,2])-x[s,2]<P['min_tap_z']:return 'shallow_or_incomplete_tap'
  if not np.all(g[s-2:s+3]<.86):return 'unstable_tool'
  if task=='play_Xylophone':
   cycle=next((u for u in cycs if u['arm']==a and u['reason']!='tap_candidate' and u['close']<=s<=u['end']),None)
   if cycle is None or s-cycle['close']<12 or cycle['end']-s<4:return 'pick_or_tool_release'
   siblings=[u for u in cycs if u['arm']==a and u['reason']=='tap_candidate' and 0<abs(u['close']-s)<=32 and abs(x[int(u['close']),2]-x[s,2])<.02]
   if not siblings:return 'unconfirmed_strike'
  if norm(y[left]-y[s])<4 or norm(y[right]-y[s])<4:return 'subcell_tap'
  l,h=left,right;kind='press' if task=='press_by_number' else 'strike';confidence=.72
 elif task in ['match_and_pick_from_conveyor','pour_liquid_into_cup']:
  if not tag or not (e['anchor'] or e['matched']):return 'uncertain_actor'
  if s<=l or b-s<8 or g[s:b+1].max()>=.86:return 'ambiguous_grasp'
  if task=='match_and_pick_from_conveyor':
   if not tag['ok'][:l+1].any():return 'target_not_visible_before_approach'
   if x[b,2]-x[s,2]<P['min_grasp_lift_m']:return 'no_completed_lift'
  else:
   if rotation_degrees(rot[a],s,b).max()<P['min_pour_angle_deg']:return 'no_tilt'
  if b>=n-3:
   k=P['hold_frames'];tail=x[-k:]
   if not (np.all(g[-k:]<.86) and norm(tail-tail[-1]).max()<=P['hold_range_m'] and rotation_degrees(rot[a],n-k,n-1).max()<=P['hold_rotation_deg']):return 'terminal_motion_unfinished'
   h=b=n-1
  elif not obs:return 'release_unverified'
  kind='lift_hold' if task=='match_and_pick_from_conveyor' else 'tilt_hold';confidence=.77
 elif task=='fold_clothes':
  contact=np.flatnonzero(g[s:b+1]<.20)
  if not len(contact):return 'no_fabric_closure'
  s+=int(contact[0])
  if not e['basic'] or x[s:b+1,2].max()-x[s,2]<.02:return 'unresolved_fabric_grasp'
  # Require contact near visible fabric, no rigid centre assumption.
  cloth=next(iter(src.values()),None)
  if cloth is None:return 'no_fabric'
  times=np.arange(s,min(b,s+6)+1);boxes=cloth['box'][times];tcp=z[a+'_tcp_2d'][times]
  if (cloth['ok'][times]&(norm(tcp-np.clip(tcp,boxes[:,:2],boxes[:,2:]))<rules['near_px'])).sum()<3:return 'fabric_contact_uncertain'
  kind='fabric_grasp';confidence=.74;ef=''
 elif task=='deposit_coin':
  g2=z[other+'_gripper'];dist=norm(z[other+'_tcp_3d']-x)
  joint=(g2[s:b+1]<.86)&(dist[s:b+1]<.08)
  if not e['basic'] or joint.sum()<3:return 'handoff_not_corroborated'
  kind='handoff';confidence=.8
 elif task=='fasten_screws':
  angle=rotation_degrees(rot[a],s,b).max()
  if not obs or not tag or not (e['anchor'] or e['matched']):return 'unmatched_screw_event'
  if angle>=45:
   if norm(y[s:b+1]-y[s]).max()<P['min_span_canvas']:return 'rotation_only_insufficient_xy'
   kind='turn_with_translation'
  elif e['basic']:kind='screw_transfer'
  else:return 'no_spatial_transfer'
 elif task=='pour_balls_into_vase':
  if not obs or not tag or not (e['anchor'] or e['matched']):return 'container_cycle_uncertain'
  if rotation_degrees(rot[a],s,b).max()<P['min_pour_angle_deg'] and not e['basic']:return 'unresolved_container_motion'
  kind='container_tilt_or_support'
 elif task=='push_T':
  if not obs or not tag or not e['matched'] or not e['anchor']:return 'push_contact_uncertain'
  kind='push';confidence=.76
 elif not e['strict']:
  # Admit a clearly bounded move without demanding both a long approach and a long retreat.
  if not (tag and obs and e['anchor'] and e['matched'] and norm(y[s:b+1]-y[s]).max()>=P['min_span_canvas'] and h>b and l<s):return 'ambiguous_or_incomplete_cycle'
  confidence=.72
 if kind not in ['press','strike'] and (span<P['min_span_canvas'] or h-l<5):return 'insufficient_xy'
 return dict(arm=a,issue=l,start=s,end=b,post_end=h,until=h,kind=kind,effect_id=ef or None,confidence=confidence,boundary_uncertain=confidence<.8,strong=bool(e['strong']),priority=bool(e.get('priority',False)))
def extract(item):
 r,cycs,prio=item;u=r['episode_uid'];task=r['task_name'];d=DEST/u;d.mkdir(exist_ok=True)
 if (d/'candidates.json').exists() and not (task=='fold_clothes' and '--refine-fold' in sys.argv):return load(d/'candidates.json')['reject']
 with np.load(A/u/'eef_tracks.npz') as f:z=dict(f)
 ann=load(r['annotation_path']);src={c['effect']:c for c in candidates(ann)}
 refs=load(A/u/'object_references.json');ev=[];reject=Counter();rot={}
 if task in ['pour_balls_into_vase','fasten_screws','match_and_pick_from_conveyor','pour_liquid_into_cup']:
  with h5py.File(r['episode_path'],'r') as f:
   for a in arms:rot[a]=Rotation.from_quat(f['state/'+a+'_ee_poses'][:][:,[4,5,6,3]])
 for e in cycs:
  e['priority']=(e['arm'],e['lo'],e['hi']) in prio
  x=qualify(e,task,z,rot,src,ann['subtasks'],cycs)
  if isinstance(x,str):reject[x]+=1;continue
  ef=x['effect_id'];ref=refs.get(ef);a=x['arm']
  good=bool(ref and ref['reference_frame'] is not None and ref['reference_frame']<=x['issue'] and (e['matched'] or e['anchor']) and x['kind'] not in ['handoff','turn_with_translation'])
  if good:
   m=readmask(A/u/ref['reference_mask'],ref['index'])
   box=src[ef]['box'][ref['reference_frame']].astype(int);i,j,I,J0=box
   good=bool(m is not None and np.count_nonzero(m)>=rules['min_mask_area'] and m[j:J0,i:I].sum()>=.9*m.sum())
  x['reference_present']=good;ev.append(x)
 ev.sort(key=lambda x:(x['arm'],x['issue']))
 save(d/'candidates.json',dict(events=ev,reject=reject,cycles=len(cycs),priority=len(prio)))
 return reject
def main():
 df=pd.read_parquet(REC/'cycles.parquet');by={u:g.to_dict('records') for u,g in df.groupby('uid')}
 p=pd.read_parquet(REC/'priority.parquet');prio={}
 for a in arms:
  for u,l,h in p[['episode_uid',a+'_start',a+'_stop']].dropna().drop_duplicates().itertuples(index=False,name=None):prio.setdefault(u,set()).add((a,int(l),int(h)))
 todo=[(r,by.get(r['episode_uid'],[]),prio.get(r['episode_uid'],set())) for r in episodes()]
 todo.sort(key=lambda x:not bool(x[-1]))
 print(len(todo),len(df),len(p),flush=True)
 with ProcessPoolExecutor(20) as pool:
  reject=Counter()
  for v in pool.map(extract,todo,chunksize=6):reject.update(v)
 save(REP/'cycle_exclusions.json',reject);print(reject)
if __name__=='__main__':main()
