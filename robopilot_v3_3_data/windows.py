from gpm import *
import pyarrow as pa,pyarrow.parquet as pq
import collections,concurrent.futures as futures
policy=yaml.safe_load((C/'sampling_policy.yaml').read_text())
def timelines(sc):
 n=sc.n
 data={}
 for arm in arms:
  g=sc.z[arm+'_gripper'];p=sc.z[arm+'_canvas']
  delta=np.linalg.norm(np.diff(p,axis=0,prepend=p[:1]),axis=1)
  event=np.abs(np.diff(g,prepend=g[0]))>.10
  labels=np.where((g<.86)|(delta>.75),'Unknown','Idle').astype('U12')
  ids=np.zeros(n,int);risk=np.zeros(n,bool);conf=np.ones(n,'f')
  name=[None];contact=np.zeros(n,bool);hold=np.zeros(n,bool)
  for j,e in enumerate(sc.schedule[arm],1):
   i,s,b,u,v=[e[k] for k in ['issue','start','end','post_end','until']]
   name.append(e['plan_id']);ids[i:v+1]=j
   labels[i:s]='Pre';labels[s:b+1]='Interaction';labels[b+1:u+1]='Post';labels[u+1:v+1]='Completed'
   contact[s]=True;risk[i:v+1]=e['boundary_uncertain'];conf[i:v+1]=e['confidence']
   for l,h in e['holds']:hold[l:h+1]=True
  data[arm]=dict(ids=ids,label=labels,name=name,event=event,contact=contact,risk=risk,conf=conf,hold=hold,stationary=delta<.35)
 return data
def metadata(r):
 uid=r['episode_uid'];sc=Sidecar(uid);n=sc.n
 assert n==r['episode_length']
 d=timelines(sc);t=np.arange(n-1);f=t[:,None]+np.arange(1,33)
 real=f<n;f=np.minimum(n-1,f);den=real.sum(1)
 cols=dict(episode_uid=[uid]*(n-1),task_name=[r['task_name']]*(n-1),t=t,real_actions=den)
 joint=np.zeros_like(real);unk=joint.copy();tail=joint.copy()
 has=np.zeros(len(t),bool);critical=has.copy();contact=has.copy();uncertain=has.copy();unknown_event=has.copy();confidence=np.ones(len(t),'f')
 for arm,v in d.items():
  ids=v['ids'];cur=ids[t];other=ids[f]!=cur[:,None]
  new=real&other&(ids[f]>0);joint|=new
  unknown=real&(v['label'][f]=='Unknown');unk|=unknown
  compatible=real&((v['label'][f]=='Completed')|((cur[:,None]>0)&(v['label'][f]=='Idle')))&~new;tail|=compatible
  active=cur>0;has|=active
  critical|=(real&v['event'][f]).any(1);contact|=(new&v['contact'][f]).any(1)
  unknown_event|=((new|unknown)&v['event'][f]).any(1)
  uncertain|=v['risk'][t];confidence=np.minimum(confidence,v['conf'][t])
  a=arm+'_';cols[a+'plan_id']=np.array(v['name'],dtype=object)[cur].tolist()
  cols[a+'phase']=v['label'][t].tolist()
  cols[a+'hold']=v['hold'][t];cols[a+'stationary']=v['stationary'][t]
  cols[a+'new_intent_ratio']=new.sum(1)/den
  cols[a+'unknown_ratio']=unknown.sum(1)/den
  cols[a+'compatible_tail_ratio']=compatible.sum(1)/den
  cols[a+'relation']=np.select([new.any(1),unknown.any(1),compatible.any(1),active],['new_intent','unknown','compatible_tail','current_plan'],default='unknown').tolist()
  # Sequence of compact per-action audit codes, never used as an input.
  codes=np.select([~real,new,unknown,compatible,active[:,None]],[255,2,3,1,0],default=3).astype('u1')
  cols[a+'relations']=[row.tobytes() for row in codes]
  for h in [16,32]:
   ft=f[:,h-1]
   labels=v['label'][ft].copy()
   labels[(ids[ft]!=cur)&active]='Completed'
   labels[~active]='Unknown';labels[~real[:,h-1]]='Padding'
   cols[a+'anchor_'+str(h)]=labels.tolist()
 cols.update(has_plan=has,joint_new_intent_ratio=joint.sum(1)/den,unknown_ratio=unk.sum(1)/den,compatible_tail_ratio=tail.sum(1)/den,critical_gripper_event=critical,unprovided_gripper_event=unknown_event,new_object_contact=contact,boundary_uncertainty=uncertain,annotation_confidence=np.where(has,confidence,0),completed_state=(d['left']['label'][t]=='Completed')|(d['right']['label'][t]=='Completed'))
 table=pa.table({k:pa.array(v,type=pa.string()) if k.endswith('plan_id') else v for k,v in cols.items()})
 return table
def bucket(table,cut):
 v=lambda k:table[k].to_numpy()
 ratio=v('joint_new_intent_ratio');unknown=v('unknown_ratio');confidence=v('annotation_confidence')
 base=(~v('has_plan'))|(ratio>cut)|(unknown>.5)|(confidence<.45)|v('new_object_contact')|v('unprovided_gripper_event')
 trans=(ratio>0)|v('boundary_uncertainty')|(confidence<.70)|(unknown>0)
 names=np.select([base,trans],['Base-replay','Guided-transition'],default='Guided-core')
 weights=np.zeros(len(names),'f')
 for k,w in policy['weights'].items():weights[names==k]=w
 left,right=v('left_phase'),v('right_phase')
 for k,w in policy['phase_weights'].items():weights[(left==k)|(right==k)]*=w
 weights[left!=right]*=policy['asynchronous_multiplier']
 return table.append_column('bucket',pa.array(names)).append_column('sample_weight',pa.array(weights))
def distribution(counts,pilot):
 total=sum(counts.values());positive=sum(v for k,v in counts.items() if k>0)
 # median nonzero crossing length, capped at 1/4 of a full horizon
 cut=0.25;cum=0
 if not pilot:
  for k,v in sorted(counts.items()):
   if k<=0:continue
   cum+=v
   if cum*2>=positive:cut=min(.25,k);break
 return dict(cut=cut,defined_on='windows with at least one issued plan',histogram={str(k):v for k,v in sorted(counts.items())},n=total,crossing=positive,pilot=pilot)
def build(rows,pilot):
 out=S/'window_parts';out.mkdir(exist_ok=True)
 def part(r):return out/(r['episode_uid']+'.parquet')
 counts=collections.Counter()
 with futures.ProcessPoolExecutor(12) as pool:
  for r,(vals,nums) in zip(rows,pool.map(partition,rows,chunksize=4)):
   counts.update(dict(zip(vals.tolist(),nums.tolist())))
 dist=distribution(counts,pilot)
 save(R/('pilot_ratios.json' if pilot else 'intent_distribution.json'),dist)
 target=(S/'pilot_windows.parquet' if pilot else M/'windows.parquet');tmp=target.with_suffix('.tmp')
 with pq.ParquetWriter(tmp,bucket(pq.read_table(part(rows[0])),dist['cut']).schema,compression='zstd') as writer:
  for i in range(0,len(rows),25):
   table=pa.concat_tables([pq.read_table(part(r)) for r in rows[i:i+25]])
   writer.write_table(bucket(table,dist['cut']))
 tmp.replace(target)
 print(target,dist['cut'],pq.ParquetFile(target).metadata.num_rows)
def partition(r):
 u=r['episode_uid'];p=S/'window_parts'/(u+'.parquet')
 stamp=(A/u/'provenance.json').stat().st_mtime
 if not p.exists() or p.stat().st_mtime<max(stamp,Path(__file__).stat().st_mtime):
  table=metadata(r);writepq(p,table)
 else:table=pq.read_table(p,columns=['has_plan','joint_new_intent_ratio'])
 return np.unique(table['joint_new_intent_ratio'].to_numpy()[table['has_plan'].to_numpy()],return_counts=True)
if __name__=='__main__':
 import sys
 from process import pilot
 train=set(load(M/'split_manifest.json')['train']);rows=[r for r in episodes() if r['episode_uid'] in train]
 small=sys.argv[1]=='pilot'
 build(pilot(rows) if small else rows,small)
