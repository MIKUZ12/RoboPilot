"""Build the user report from finalized V3.4 data, without decoding RGB again."""
from shared import *
import pyarrow.parquet as pq
from examples import special

def main():
 js=load(REP/'guidance_type_distribution.json');c=js['counts'];pc=js['pair_quality']
 p=pd.read_csv(REP/'coverage_by_task.csv').set_index('task_name')
 m=pq.read_table(MAN/'sampling_metadata.parquet',columns=['gpm_valid_16','gpm_valid_32','priority_candidate','legacy_guided','left_source','right_source','left_unprovided_after_plan','right_unprovided_after_plan'])
 w=pd.read_parquet(MAN/'windows.parquet',columns=['task_name','quality','left_type','right_type'])
 valid=[m[f'gpm_valid_{h}'].combine_chunks().values.to_numpy(zero_copy_only=False).reshape(-1,8).any(axis=1) for h in cfg['anchors']]
 g=w.quality.ne('Replay')
 for k,x in [('valid_anchor',valid[0]|valid[1]),('two_valid_anchors',valid[0]&valid[1])]:
  p[k]=(g&x).groupby(w.task_name).sum()
 p.to_csv(REP/'coverage_by_task.csv')
 v=int(p.valid_anchor.sum());both=int(p.two_valid_anchors.sum())
 check=load(REP/'loader_checks.json')
 rr=pd.DataFrame(load(REP/'repair_results.json'))
 ri=pd.read_parquet(MAN/'interactions.parquet')
 u=ri[ri.source.eq('repair')].groupby('task_name').size()
 fixes=rr.groupby('task').agg(episodes=('uid','nunique'),effects=('effect','count'),requests=('requests','sum'),recovered_frames=('dual_ok','sum'))
 fixes['numeric']=rr.reason.eq('verified').groupby(rr.task).sum()
 fixes['accepted']=u.reindex(fixes.index,fill_value=0)
 fixes.to_csv(REP/'repair_by_task.csv')
 prior=pd.read_csv(REC/'effects.csv');prior=prior[prior.group.isin(['eight','other'])]
 prev=prior.groupby('task')[['track','small_any','association','boundary','veto','only_track']].sum()
 prev.to_csv(REP/'previous_effect_failures.csv')
 assert sum(row['all'] for row in pc.values())==c['total']==p.total.sum()
 assert sum(row['guided'] for row in pc.values())==c['formal']==p.formal.sum()
 assert c['formal_any_A']+c['formal_B_no_A']==c['formal']
 assert c['formal_any_A']+c['formal_any_B']-c['formal_AB']==c['formal']
 assert c['old_A_formal']+c['existing_A_former_replay']+c['repaired_A_new']==c['formal_any_A']
 assert c['formal']==c['old_guided']-c['old_to_replay']+c['former_replay_now_formal']
 def fmt(k):return f'{c[k]:,}'
 def pct(x):return f'{100*x/c["total"]:.2f}%'
 out=[]
 def put(s):out.append(s.strip()+'\n')
 def table(header,rows):
  out.append('| '+' | '.join(header.split())+' |')
  out.append('|:--|'+'--:|'*(len(header.split())-1))
  for row in rows:out.append('| '+' | '.join(f'{int(v):,}' if isinstance(v,(int,np.integer,float,np.floating)) else str(v) for v in row)+' |')
  out.append('')
 put(f"""# RoboPilot V3.4 全量空间引导恢复

35 个任务、3,500 条演示的 {fmt('total')} 个原生窗口全部保留。以 episode_uid 和 t 去重，逐行与 V3.3 比对，两份新清单顺序一致。{fmt('whole_episodes_guided')} 条演示有 Core 或 Transition。仅使用原生训练划分，未训练、未重新同步或复制 RGB。

## 覆盖口径

- 有至少一臂静态计划的窗口共 {fmt('assigned')} 个，占 {pct(c['assigned'])}。其中 {c['assigned']-c['formal']:,} 个仍属 Replay。另有 {fmt('CC')} 个双臂均无条件。
- 用于引导采样的 Core 加 Transition 共 **{fmt('formal')} 个，占 {pct(c['formal'])}**。V3.3 为 {fmt('old_guided')} 个，占 {pct(c['old_guided'])}。增量 {c['formal']-c['old_guided']:,}。这些数字衡量离线规则覆盖，不能据此推断策略成功率。
- 至少一个锚点有有效监督的引导窗口共 {v:,} 个，占全库 {pct(v)}，两个锚点均有监督的有 {both:,} 个。{c['formal']-v:,} 个没有有效锚点，含 {fmt('formally_guided_no_future_anchor')} 个尾部不足 16 步的窗口。有效的完成态允许路径已清零。
- 质量分类互斥。Core {fmt('core')}，Transition {fmt('transition')}，Replay {fmt('replay')}。不预设采样权重。训练只在前两桶使用引导时请设置 replay_as_base=True。默认加载器保留 Replay 中已分配的计划供审计。""")
 put('## 从候选到正式标注')
 table('来源 原窗口 有计划 含B 正式引导 正式含B C/C',[(label,*[c[key+'_'+k] for k in ['total','assigned','B','formal','formal_B','CC']]) for label,key in [('优先候选','priority'),('原双臂筛选候选（含优先）','conservative'),('其余旧回放','additional'),('纯回放演示','pure_base'),('除八类外的纯回放','other_pure_base'),('原混合演示的回放','base_in_mixed')]])
 put(f"""首三行与末三行是两种分组方式，各组存在包含关系。1,473 条原纯回放中 {fmt('pure_base_episodes_guided')} 条恢复了引导，其中除八类外的 673 条中恢复 {fmt('other_pure_base_episodes_guided')} 条。优先候选中 8,544 个仍保留 Replay，原因见 guidance_type_distribution.json。旧候选不等同于新计划，存在同臂区间竞争和修复升级。候选来自已有抓持与敲击周期，未穷举所有自由空间或非抓持动作。

19,035 个原始单臂候选中有 14,037 个通过几何和任务证据检查，含全部 2,754 个优先事件。与旧计划排重、解决同臂冲突后，清单有 6,272 个沿用的 A、2 个修复 A 和 8,166 个 B。B 中 4,222 个带参考。这 14,037 个候选中除 8,168 个新增计划外，其余与已保留计划重合或冲突。使用 V3.3 的真实 TCP、稀疏化与有序弧长映射。按压和敲击额外保留实测低点。在线输入只读完整静态条件，时序信息限离线审计与监督。

367 个旧 A 的接近或撤离段原本包含相邻的抓持。只在 V3.4 增量中调整连接路径，原物体段保留。旧引导窗口中 {fmt('old_A_still_assigned')} 个仍有 A，{fmt('old_A_to_B_only')} 个改为仅含 B 的类型组合。旧引导转 Replay 共 {fmt('old_to_replay')} 个，旧回放新进引导 {fmt('former_replay_now_formal')} 个。""")
 table('正式引导互斥来源 窗口',[(label,c[k]) for label,k in [('原引导且保留A','old_A_formal'),('旧回放中的既有A','existing_A_former_replay'),('修复后新增A','repaired_A_new'),('有B无A','formal_B_no_A')]])
 put(f"""正式含 A 为 {fmt('formal_any_A')}，含 B 为 {fmt('formal_any_B')}，两者重叠 {fmt('formal_AB')}。含 B 时只要有一只 B 臂具备合法参考就计为带参考。正式含 B 中 {fmt('formal_B_ref')} 个带参考，{fmt('formal_B_no_ref')} 个无参考。若只算从旧回放进入引导且有 B 的 {fmt('new_B_former_replay')} 个，分别为 {fmt('new_B_ref')} 和 {fmt('new_B_no_ref')}。若按 A 优先去重，纯 B 或 B/C 的 {fmt('formal_B_no_A')} 个中分别为 {fmt('formal_B_no_A_ref')} 和 {fmt('formal_B_no_A_no_ref')}。""")
 put('## 左右臂组合与质量')
 table('左/右 分配总数 Core Transition Replay 正式引导',[(k[0]+'/'+k[1],*[x[j] for j in ['all','Core','Transition','Replay','guided']]) for k,x in pc.items()])
 put("""25% 沿用旧数据的跨意图比例上限，同时判定新接触代理、未提供的关键夹爪变化、证据分数和明显的未引导运动。未知超过一半且存在未提供的显著运动时进 Replay，包括已给计划结束后的同臂运动。对低运动采用位移 1 cm、累计长度 2 cm 和夹爪变化 0.1 的判据。闭合静止单独保留未知语义，未直接推断空闲。置信度小于 0.45 进入回放，低于 0.7 或边界、意图、未提供的运动有不确定性时至少是 Transition。未改变动作和视频补齐。""")
 table('Replay首要归因 窗口',[(k,v) for k,v in js['quality_reasons'].items() if k not in ['core','transition']])
 put('## 八类特殊任务')
 why=['双臂抓持期间三维接近共同支持交接判断。未确认交接的周期不纳入。','区分搬运和带平移的旋转。1,434 个主要是旋转的周期没有足够二维位移。','要求闭合、局部接触布料和提起证据，只给末端轨迹。','仅 1 条演示满足终态持稳，末尾五帧保持闭合、相对末点位移不超 5 毫米且姿态变化不超 5 度。93 条末段仍在运动，5 条投影或连续性异常，1 条缺早期可见目标。','使用持工具期间重复下击和回弹，未宣称获得工具尖端轨迹。下一击常已进入 32 步窗口。','使用容器持握、倾倒或支撑所对应的 EEF 运动，保留语言。','姿态变化与稳定终态共同判定，79 个周期末段仍在运动。','按三维下压和回弹分周期。短周期常在下一锚点前结束，后续按键涉及新意图。']
 table('任务 原窗口 已分配 正式 覆盖率 有引导演示 t+16前完成B 不足16步',[(k,p.loc[k,'total'],p.loc[k,'assigned'],p.loc[k,'formal'],f"{p.loc[k,'coverage_pct']:.2f}%",p.loc[k,'guided_episodes'],p.loc[k,'B_completed_by16'],p.loc[k,'B_before16_padding']) for k in special])
 for k,x in zip(special,why):out.append('- '+k+'　'+x)
 put(f"""\n
以上八类均通过 B 恢复。短周期受原生时间采样限制。全库正式含 B 中 {fmt('B_completed_by16')} 个在 t+16 已完成所有已给 B 路径，另有 {fmt('B_before16_padding')} 个不足 16 步。建议独立观察仍有路径的锚点和完成态，保留当前锚点定义及原始逐帧标签。

旧物体候选的失败证据按效果计数，可以重叠。低位移要求轨迹范围小于 15 像素、有效比例至少 90%、最长缺口不超过 4 帧。原规则提前返回会影响后续原因的可观测性。""")
 table('任务 跟踪失败 低位移 关联失败 边界失败 旧任务拒绝',[(k,*prev.loc[k,['track','small_any','association','boundary','veto']].tolist()) for k in special])
 put('## 按需补分割')
 table('任务 演示 效果 请求帧 数值通过 复核通过 分配窗口 正式窗口',[(k,r.episodes,r.effects,r.requests,r.numeric,r.accepted,p.loc[k,'repaired_A'],p.loc[k,'repaired_A_formal']) for k,r in fixes.iterrows()])
 put("""五项任务中只针对失败原因单一且为遮挡或身份缺口的效果进行恢复。已记录身份跳变、混合失败的效果不自动修复。已有 SAM3 框提示 SAM2.1 tiny，使用合法参考外观、其他实例排除、前后向 LK、端点一致性及夹爪共运动。1,186 个效果中 365 个源框或参考不足，766 个未通过外观、身份或光流，49 个仍有缺口，2 个参与臂不明确。通过数值检查的 4 个中，井字棋两例的棋子无法与手指或棋盘可靠区分，复核后仅接纳蛋架与插管各 1 个。升级的 201 个窗口中 153 个进入引导。它们已具备 EEF 条件，升级改善了语义，不能再把它们作为额外 B 窗口相加。""")
 put('## 35 项任务全表')
 table('任务 总窗口 V3.3引导 已分配 含A引导 含B引导 Core Transition Replay 正式引导 覆盖率',[(k,r.total,r.old_guided,r.assigned,r.formal_any_A,r.formal_any_B,r.core,r.transition,r.replay,r.formal,f'{r.coverage_pct:.2f}%') for k,r in p.iterrows()])
 put(f"""## 检查与限制

真实 Loader 检查 {len(check['samples'])} 个窗口，覆盖九种组合、八类任务、两笔修复、跨计划、尾部补齐和 B 参考有无。逐样比较原生 RGB、语言、动作、状态和掩码。检查 6 通道条件、两张 8×48×40 GPM、无效位、腕部屏蔽、静态条件和可逆 Pixel-unshuffle。{check['completed_anchors']} 个单臂锚点在计划完成后，其中 {check['crossed_next_plan']} 个已进入新计划，旧路径均为有效零且未切换。抽检不等同于逐窗口解码和人工确认所有物理交互。抓持、操作、工具和终态语义均由物理线索推断，缺乏独立接触真值，旧 A 和继承的参考掩码仍可能有误。

详见 README.md 的复现步骤、数据接口及 visualizations 中的实例。remaining_failure_causes.csv 分开统计周期、合并冲突、修复效果与回放窗口，单位不同不能相加。""")
 (REP/'final_recovery_report.md').write_text('\n'.join(out)+'\n')
 print('anchors',v,both,pct(v));print(fixes.to_string())
if __name__=='__main__':main()
