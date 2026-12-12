"""Additional real examples for tasks where the deterministic first demo lacked guidance."""
from visuals import *
from collections import defaultdict
import pyarrow.parquet as pq
def extra(r):
 return render(r,R/'visualizations')
if __name__=='__main__':
 out=R/'visualizations';out.mkdir(exist_ok=True)
 rows=episodes();seen=set()
 groups=defaultdict(list)
 for r in rows:
  task=r['task_name']
  if task not in seen:seen.add(task)
  groups[task].append(r)
 df=pq.read_table(M/'windows.parquet',columns=['episode_uid','t','bucket','left_plan_id','right_plan_id','joint_new_intent_ratio']).to_pandas()
 selected=[];examples={}
 for task,rs in groups.items():
  if load(A/rs[0]['episode_uid']/'complete_plans.json') and task not in ['swap_T','push_T','fill_pen_holder']:continue
  d=df[df.episode_uid.isin([r['episode_uid'] for r in rs])&(df.bucket!='Base-replay')]
  if not len(d):continue
  both=d.left_plan_id.notna()&d.right_plan_id.notna()
  pool=d[both] if both.any() else d
  uid=pool.iloc[0].episode_uid;examples[task]=dict(uid=uid,t=int(pool.iloc[0].t),both=bool(both.any()))
  if uid!=rs[0]['episode_uid']:selected.append(next(r for r in rs if r['episode_uid']==uid))
 save(out/'additional_examples.json',examples)
 with futures.ProcessPoolExecutor(6) as executor:print(list(executor.map(extra,selected)))
