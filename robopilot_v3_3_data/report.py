from common import *
import collections,concurrent.futures as futures,subprocess
import pandas as pd,pyarrow.parquet as pq
from windows import policy
Counter=collections.Counter
def summarize(r):
 uid=r['episode_uid'];q=A/uid;task=r['task_name'];n=r['episode_length']
 if not (q/'provenance.json').exists():
  return dict(failure=load(S/(uid+'.json')) if (S/(uid+'.json')).exists() else {'episode_uid':uid,'error':'no sidecar'})
 prov=load(q/'provenance.json');refs=load(q/'object_references.json')
 plans=load(q/'complete_plans.json');events=load(q/'interaction_intervals.json');assoc=load(q/'arm_object_associations.json')
 raw=Counter(episodes=1,frames=n,windows=n-1,projected=prov['projected'],arm_frames=2*n,ref=sum(o['reference_frame'] is not None for o in refs.values()),candidates=len(refs),tracked=prov['object_valid'],object_frames=prov['object_frames'],associated=sum(a['participants']!='Unknown' for a in assoc),planned_effects=len({x['effect_id'] for x in events}),plans=len(plans),three_phase=sum(all(x['phase_present']) for x in plans.values()),both=sum(s==2 for s in Counter(e['effect_id'] for e in events).values()),left=sum(x['arm']=='left' for x in events),right=sum(x['arm']=='right' for x in events))
 raw[prov['status']]+=1
 reasons=Counter(reason for a in assoc for reason in a['reasons'])
 if not plans:raw['no_plan']+=1
 links={q['plan_id']:q for q in events}
 ef_by_arm={a:np.zeros(n,dtype=int) for a in arms}
 good={a:np.zeros((n,2),bool) for a in arms}
 with np.load(q/'progress_mapping.npz') as pm,np.load(q/'eef_tracks.npz') as z:
  for x in events:
   pid=x['plan_id'];a=x['arm'];ef=x['effect_id']
   assert refs[ef]['reference_frame']<=x['issue'] and not ef_by_arm[a][x['issue']:x['until']+1].any()
   ef_by_arm[a][x['issue']:x['until']+1]=1
   assert x['issue']<=x['start']<=x['end']<=x['post_end']<=x['until']<n
   u=pm[pid+'_object_valid'];first=int(pm[pid+'_object_start'])
   assert np.isfinite(pm[pid+'_object_dense']).all()
   for j,h in enumerate((16,32)):
    ts=np.arange(x['issue'],min(n-h,x['until']+1))
    target=ts+h
    m=(target>=first)&(target<first+len(u))
    valid=np.ones(len(ts),bool);valid[m]=u[target[m]-first]
    eff=(target<x['start'])|(target>x['end'])
    valid[eff]&=z[a+'_projection_valid'][target[eff]]
    good[a][ts,j]=valid
   x.update(episode_uid=uid,task_name=task,has_all_phases=all(plans[pid]['phase_present']),reference_frame=refs[ef]['reference_frame'],shared=sum(e['effect_id']==ef for e in events)==2)
 return dict(uid=uid,task=task,raw=raw,reasons=reasons,events=events,good=np.stack([good[a][:-1] for a in arms],axis=1),prov=prov)
def pct(a,b):return round(a/b,6) if b else None
def stats(raw):
 den=dict(EEF_projection=('projected','arm_frames'),reference_mask=('ref','candidates'),object_track=('tracked','object_frames'),arm_object_association=('associated','candidates'),effect_with_plan=('planned_effects','candidates'),three_phase_given_plan=('three_phase','plans'),guided_sample=('guided','windows'),future_GPM=('valid_anchors','provided_anchors'),future_GPM_all_arm_anchors=('valid_anchors','real_anchors'))
 return dict(counts=dict(raw),rates={k:pct(raw[a],raw[b]) for k,(a,b) in den.items()})
def ratio(x):return round(float(x.mean()),6)
def distribution(df):
 out={}
 for k in ['left_phase','right_phase','left_anchor_16','right_anchor_16','left_anchor_32','right_anchor_32','bucket','left_relation','right_relation']:
  out[k]=df[k].value_counts().to_dict()
 out['pairs']=(df.left_phase+' / '+df.right_phase).value_counts().to_dict()
 for k in ['completed_state','left_hold','right_hold','left_stationary','right_stationary','critical_gripper_event','new_object_contact','boundary_uncertainty']:
  out[k]=int(df[k].sum())
 out['completed_stationary']=int((((df.left_phase=='Completed')&df.left_stationary)|((df.right_phase=='Completed')&df.right_stationary)).sum())
 out['crossing']={k:dict(window_rate=ratio(df[k]>0),mean_action_fraction=ratio(df[k])) for k in ['left_new_intent_ratio','right_new_intent_ratio','joint_new_intent_ratio','compatible_tail_ratio','unknown_ratio']}
 return out
def main():
 rows=episodes();all_events=[];taskstat=collections.defaultdict(Counter);reasons=collections.defaultdict(Counter);failed=[];status=[];validity=[]
 with futures.ProcessPoolExecutor(20) as pool:
  for item in pool.map(summarize,rows,chunksize=5):
   if 'failure' in item:failed.append(item['failure']);continue
   task=item['task'];all_events.extend(item['events']);taskstat[task].update(item['raw']);reasons[task].update(item['reasons']);validity.append(item['good'])
   status.append({k:v for k,v in item['prov'].items() if k!='rules'})
 save(R/'failed_episodes.json',failed)
 writepq(M/'episode_status.parquet',status)
 if failed:raise RuntimeError(f'{len(failed)} missing episodes, see failed_episodes.json')
 writepq(M/'interactions.parquet',all_events)
 alias=M/'interaction_manifest.parquet'
 if alias.exists():alias.unlink()
 os.link(M/'interactions.parquet',alias)
 df=pq.read_table(M/'windows.parquet').to_pandas()
 assert len(df)==sum(r['episode_length']-1 for r in rows)
 assert list(df.loc[df.t==0,'episode_uid'])==[r['episode_uid'] for r in rows]
 valid=np.concatenate(validity)
 for task,d in df.groupby('task_name'):
  raw=taskstat[task];guided=d.bucket!='Base-replay'
  raw['base_only']=int(raw['episodes']-d.loc[guided,'episode_uid'].nunique())
  raw['guided']=int(guided.sum());raw['core']=int((d.bucket=='Guided-core').sum());raw['transition']=raw['guided']-raw['core']
  real=d.real_actions.to_numpy()[:,None]>=np.array([16,32])
  provided=d[['left_plan_id','right_plan_id']].notna().to_numpy()&guided.to_numpy()[:,None]
  raw['real_anchors']=2*int(real.sum());raw['provided_anchors']=int((real[:,None,:]&provided[:,:,None]).sum())
  raw['valid_anchors']=int((valid[d.index]&provided[:,:,None]).sum())
  assert raw['valid_anchors']<=raw['provided_anchors']
 total=sum(taskstat.values(),Counter());totals=stats(total)
 coverage=dict(total=totals,per_task={task:stats(c) for task,c in taskstat.items()},reasons=reasons)
 save(R/'annotation_coverage.json',coverage)
 phases=distribution(df);save(R/'phase_distribution.json',dict(total=phases,per_task={t:distribution(d) for t,d in df.groupby('task_name')}))
 dist=load(R/'intent_distribution.json')
 save(R/'boundary_statistics.json',dict(distribution=dist,all=phases['crossing'],by_bucket={k:distribution(g)['crossing'] for k,g in df.groupby('bucket')},sampling=policy))
 git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
 save(R/'summary.json',dict(tasks=len(taskstat),totals=totals,phases=phases,cut=dist['cut'],failed=len(failed),commit=git))
 lines=['# RoboPilot V3.3 · RoboDojo 数据处理报告','',f"处理 {len(taskstat)} 个任务，{total['episodes']:,} 条示范，{total['frames']:,} 帧，{len(df):,} 个原生窗口。所有候选均未触发降级的示范 {total['success']:,} 条，部分或全部降级 {total['degraded']:,} 条，失败 {len(failed)} 条。{total['no_plan']:,} 条没有保留计划，另有 {total['base_only']-total['no_plan']:,} 条虽有计划但没有可引导窗口。共 {total['base_only']:,} 条仅供 Base-replay。",f"左臂 {total['left']:,}、右臂 {total['right']:,} 条有效计划，双臂共享 {total['both']:,} 个效果。每条计划对应一次筛选后的物理交互假设。{total['three_phase']:,} 条包含全部三个阶段。",'','## 按任务覆盖率','', '投影以双臂帧计。参考和关联以合并后候选为分母。跟踪以候选物体帧为分母。三阶段按保留计划计。GPM 按实际下发且未填充的单臂锚点计，要求该锚点四个通道可用。引导按全部原生窗口计。空分母记为 —。','','|任务|示范|窗口|投影|参考|跟踪|关联|三阶段|GPM|引导|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for t,v in [('总计',total),*sorted(taskstat.items())]:
  rates=stats(v)['rates']
  lines.append('|'+t+f"|{v['episodes']}|{v['windows']}|"+'|'.join('—' if rates[k] is None else f'{rates[k]:.2%}' for k in ['EEF_projection','reference_mask','object_track','arm_object_association','three_phase_given_plan','future_GPM','guided_sample'])+'|')
 lines+=['','## 窗口与阶段','',f"实际引导 {total['guided']:,} 个窗口，覆盖 {total['episodes']-total['base_only']:,} 条示范。Guided-core {total['core']:,}，Guided-transition {total['transition']:,}，Base-replay {total['windows']-total['guided']:,}。GPM 可用锚点 {total['valid_anchors']:,}，占引导分支非填充锚点的 {total['valid_anchors']/total['provided_anchors']:.2%}，占所有真实单臂锚点的 {total['valid_anchors']/total['real_anchors']:.2%}。",'', '仅有基础回放的任务包括 '+ '、'.join(t for t,v in sorted(taskstat.items()) if not v['guided'])+'。其中输送带任务经参考和跟踪筛选后无有效计划，其他七类按当前原型的表示能力保守降级。','','',f"新意图占比以真实动作数为分母，联合比例按两臂并集计算。在有计划、发生跨界的窗口中取跨界比例中位数，上限为 25%。实测采用 {dist['cut']:.2%}。新物体接触、未提供的关键夹爪事件、低置信或未知动作过半均转普通监督。三桶初始等权，保留自然分布。", '', '下列锚点相对于窗口起点的计划计算。Unknown 含未下发计划，Padding 只对应原生尾部。','','```json',json.dumps(phases,ensure_ascii=False,indent=2),'```','','## 解释边界','', '同步示范有单次移位标记，未再次同步。没有独立时间戳、接触、深度、仿真物体位姿或实例分割真值。接触和保持是代理判断。单目标候选的实例 ID 仅在本次交互内有效。未知区间保留普通动作和语言。参考只取发布时或更早时刻的真实 SAM2 掩码，排除有未来回填记录的框。','', '落盘的物体轨迹包含不可用候选，训练只读取有计划且被选入引导桶的子集。遮挡、身份跳变、变形、部分交接、纯旋转、工具操作和未观察到释放的长保持均可能缺少引导。跟踪采用 SAM2 与双向 LK，覆盖率无法代替轨迹精度。', '', '系统按单个实体的运动强度、共动、接近、夹爪状态分段。相邻同臂连接先归撤离，到停顿、两次交互中点或撤离上限后转入接近。计划发布时间为离线模拟，和真实智能体决策无关。时间锚点仍需模型侧验证。','', '代表样本检查和实际抽查范围见 pilot_gate_report.md。逐任务阶段、降级原因和跨界详表分别见 phase_distribution.json、annotation_coverage.json 与 boundary_statistics.json。','',f'报告生成时本地提交 `{git}`。复现步骤和字段说明见上级目录 README.md。']
 (R/'final_data_report.md').write_text('\n'.join(lines)+'\n')
 print(totals,phases['bucket'],phases['crossing'],flush=True)
if __name__=='__main__':main()
