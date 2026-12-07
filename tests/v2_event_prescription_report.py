"""Report and hash the prescription revision, with deterministic census verification."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import subprocess

import yaml

from v2_canonical_resync import digest
from v2_event_final_build import lines
from v2_event_prescription_physics import RESYNC,V1
from v2_event_prescription_review import csv_read


def md(path):
    return f'[{path.name}]({path})'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def num(n):
    return f'{int(n):,}'


def rate(n):
    return f'{float(n):.2%}' if n not in ('',None) else '—'


def triple(r):
    return f"{float(r['p50_nonzero']):g} / {float(r['p95_nonzero']):g} / {int(r['max_nonzero']):,}" if r['p50_nonzero'] else '—'


def validate(out,counts):
    fixtures=csv_read(out/'window_7074_disposition.csv')
    book=csv_read(out/'task9_39_terminal_audit.csv')
    assert len(fixtures)==len({(r['row'],r['t']) for r in fixtures})==7074
    assert sum('held_continuity_unverified' in r['reason'] for r in fixtures)==6925
    assert sum(r['recovered']=='True' for r in fixtures)==counts['recovered_7074']
    assert len(book)==39 and sum(r['final_command']=='CLOSE' for r in book)==38
    assert sum(r['terminal_category']=='GOAL_COMPLETE_HELD' for r in book)==6
    for source in ('expert','cf'):
        wi=list(lines(out/f'{source}_16_index.jsonl.gz'))
        assert len(wi)==counts[source]==len({(r['row'],r['t'],r['length']) for r in wi})
        assert all(r['length']==16 and r['source']==source for r in wi)
    for name in ('Exp_A','Exp_B_natural','Exp_B_targeted'):
        with gzip.open(out/f'{name}_batch_audit.csv.gz','rt',newline='') as f:
            steps=list(csv.DictReader(f))
        assert len(steps)==8000
        a=name=='Exp_A'
        assert all(int(r['expert'])==(64 if a else 56) and int(r['cf'])==(0 if a else 8)
                   and int(r['unique_episodes'])==64 and int(r['unique_cf_forks'])==(0 if a else 8) for r in steps)
        assert sum(int(r['expert_light']) for r in steps)==(76800 if a else 67200)
        if name=='Exp_B_targeted':
            assert [sum(int(r[k]) for r in steps) for k in ('A_interaction','B_held','B_free')]==[25600,25600,12800]
    assert all(r['retained']=='True' and r['extra_experience_count']=='0' for r in csv_read(out/'cf_62_raw_pairs_rechecked.csv'))
    assert len(csv_read(out/'cf_62_raw_pairs_rechecked.csv'))==62
    for exp in ('a','b'):
        config=yaml.safe_load((out/f'resolved_config_exp_{exp}.yaml').read_text())
        assert config['data']['valid_lengths']==[16] and config['data']['partial_tail_probability']==0
        assert config['data']['cf_internal_mode'] is None and not config['status']['launch']
    return fixtures,book


def main(out):
    counts=json.loads((out/'review_summary.json').read_text())
    shapes=json.loads((out/'path_1_2px_summary.json').read_text())
    fixtures,book=validate(out,counts)
    yellow=[w for w in fixtures if w['task']=='7' and w['old_intent'].startswith('PLACE/white_yellow_mug_1/')]
    assert len(yellow)==642
    saved_yellow=sum(r['recovered']=='True' for r in yellow)
    yellow_why=Counter((w['review'],w['recovered']) for w in yellow)
    covered=csv_read(out/'expert_focus_coverage.csv')
    def section4(r):
        return ((int(r['task']),r['object'],r['operation']) in {
            (0,'moka_pot_1','PICK'),(4,'cream_cheese_1','PICK'),(7,'white_yellow_mug_1','PLACE'),(9,'black_book_1','PLACE')})
    focus=[r for r in covered if section4(r)]
    loaded_goal=sum(r['stable_target_support']=='True' for r in book)
    pts=csv_read(out/'sampling_exposure_distributions.csv')
    budgets=csv_read(out/'sampling_exact_budgets.csv')
    categories=csv_read(out/'cf_categories.csv')
    stage_hash=digest(V1/'manifest.json')
    evidence=list(lines(out/'physical_evidence.jsonl'))
    phys_frames=sum(len({int(t) for obj in e['frames'].values() for t in obj}) for e in evidence)
    dual_object_rows={r['row'] for r in evidence if len({g[1] for g in r['goal_defs'] if g[0] in ('on','in')})>1}
    multi=[w for w in fixtures if int(w['local_true_global_false_frames'])>0]
    dual=[w for w in multi if int(w['row']) in dual_object_rows]
    gaps=Counter(g['classification'] for e in lines(out/'continuity_operation_evidence.jsonl') if 'operation_id' in e
                 for g in e['gaps'])
    text=[
       '# V2-Event Phase 1 Final v1.1　物理复核与首轮配方','',
       '读取范围为 Canonical-Resync Expert Train 和既有 Quality CF Train。原始 Episode、动作、像素数据、模型权重和 Phase 1 Final v1 均原样保留。本轮只输出索引、配方与抽样模拟，optimizer update 为 0。',
       '',
       '## 1. Expert 窗口复核','',
       f"逐窗复核 7,074 个旧移除起点，其中 6,925 个涉及持物连续性。对有必要查证接触的 {len(evidence)} 条 Train Episode，直接在归档状态上执行 {num(phys_frames)} 个 MuJoCo forward。每帧接触几何对、夹爪三维中点均与 Resync 记录核对一致。原生谓词取同帧 Resync 的逐目标记录，终态另与原生成功存档核对，全程无控制步推进。",
       '',
       table(['归因','窗口数','重纳入'],[[k,num(c['windows']),num(c['recovered'])] for k,c in counts['removed_groups'].items()]),'',
       table(['落在搬运区间的接触间歇分类','间歇段数'],[[k,num(gaps[k])] for k in
             ('original_bilateral_bridged','brief_bracketed_support_interruption','target_supported_settling',
              'confirmed_unsupported_fall_or_loss','insufficient_support_or_grip_evidence')]),'',
       '间歇段分母与窗口分母分开。旧筛选按整个操作拒收，部分被移除的 16 步窗口自身没有覆盖接触间歇。此处没有确认无支撑掉落的间歇，已识别的其他 DROP 操作仍按原标签隔离。',
       '',
       '独立支持证据来自非机器人表面的向上接触载荷，合并法向与切向分量，同一支撑体合计至少达物体重力的 10%。临时支撑要求前后双指证据、同一物体、小幅位置变化和 CLOSE 位姿连续性。目标支撑必须同时匹配所属目标与其原生谓词，目标放置另核对三帧稳定接触。现有 2 帧、指宽和相对姿态通用桥接规则保持原值。固定转动部件依赖真实接触和各自的原生谓词变更证据。',
       '',
       f"局部谓词复核发现 {num(len(multi))} 个移除窗所在操作存在本物体谓词成立而任务全局谓词未成立的时刻，其中 {num(len(dual))} 个属于两个放置目标对象的任务。此类局部成功以本物体谓词和目标支撑共同判定。v1 的释放证据本身按对象查询谓词，未发现误用全局谓词导致这批窗被拒收。其他物体先满足的谓词不能证明当前物体放对，也不能补足持物证据。逐窗证据保留局部真／全局假的帧数与具体支持情况。",
       '',
       f"Task 7 黄杯 Place 从 Resync 的 1,188 窗降到 v1 的 546 窗，减少的 642 个起点按以下证据复核。恢复 {num(saved_yellow)} 个，最终 **{num(546+saved_yellow)}** 个。获准恢复的窗口保持原 Operation 目标、真实控制时间索引和 Raw 路径坐标约束。",
       '',
       table(['黄杯移除归因','恢复','窗口'],[[k,r,num(n)] for (k,r),n in sorted(yellow_why.items())]),
       '',
       table(['Task','对象','操作','Terminal','v1','v1.1'],
                [[r['task'],r['object'],r['operation'],r['terminal'],num(r['prior_w']),num(r['final_w'])] for r in focus]),
       '',
       md(out/'window_7074_disposition.csv')+' · '+md(out/'continuity_operation_evidence.jsonl')+' · '+md(out/'expert_focus_coverage.csv'),
       '',
       '## 2. Task 9 的 39 条黑书示范','',
       f"38 条末动作是 CLOSE，6 条达到原先要求的终态末三帧双指持物。末动作命令与物理持物量是独立证据。39 条的命令原值、实际指宽、Held、手-物接触、物-目标几何接触、目标载荷、原生谓词与前后入池计数逐条记录。",
       '',
       table(['归档终态证据','Episode'],[[k,n] for k,n in counts['book_terminal'].items()]),'',
       table(['可用的物理终点类型','Episode'],[[k,n] for k,n in counts['book_recovery_modes'].items()]),
       '',
       f"稳定目标支撑终态记录 {loaded_goal} 条。持物到达前缀只截到真实、连续三帧同时满足原生目标和双指持物的观测，完整终态仍单独报告。支持终止使用原始成功边界和 Terminal CLOSE。新增 {num(counts['added_task9_windows'])} 个物理窗口，另有 {num(counts['relabelled_task9_windows'])} 个旧物理起点更新操作归属。Task 9 Place 从 {num(counts['book_place_windows_prior'])} 增至 {num(counts['book_place_windows_final'])} 窗。",
       '',
       md(out/'task9_39_terminal_audit.csv')+' · '+md(out/'task9_supported_window_delta.csv'),
       '',
       '## 3. 首轮配方与质量池','',
       f"完整 16 步 Expert {num(counts['expert'])} 窗，覆盖 {counts['expert_episodes']} 条 Episode。Quality CF {num(counts['cf'])} 窗。尾窗、Recovery 和 Reset 的实验采样权重均为 0，复杂清洗关闭。",
       '',
       f"Expert 为 85% Raw 与 15% 1–2 px 极轻法向增强。候选库有 {num(shapes['eligible_operations'])} 个可增强 Operation，覆盖 {num(shapes['eligible_windows'])} 个 Expert 窗。原样条算法及 32 点路径限幅保留。先抽具体物理窗，再从具备安全轻增强的窗中选出本批增强槽位。每五批严格完成 85/15，真实 RGB 和动作按原索引读取。全部 CF 使用 Raw。",
       '',
       table(['CF 内部类别','窗口','Episode','Fork','池内窗口占比'],
               [[r['category'],num(r['windows']),num(r['episode_count']),num(r['fork_count']),rate(r['pool_share'])] for r in categories]),
       '',
       '62 对历史严格同初态在最终合格池均保留。复算双分支初态物理指纹、RGB／控制器快照与真实路径差异，各对引用现有窗口，物理经验计数增量为 0。',
       '',
       md(out/'resolved_config_exp_a.yaml')+' · '+md(out/'resolved_config_exp_b.yaml')+' · '+md(out/'cf_62_raw_pairs_rechecked.csv'),
       '',
       '## 4. 512,000 次实跑采样模拟','',
       table(['方案','Expert','CF','Expert Raw / 轻增强','CF A / 持物 B / 自由 B'],
             [[r['scenario'],num(r['expert']),num(r['cf']),num(r['expert_raw'])+' / '+num(r['expert_light']),
               ' / '.join(num(r[k]) for k in ('A_interaction','B_held','B_free'))] for r in budgets]),'',
       '每个方案实跑 8,000 个全局批次。Exp A 每批 64 Expert，Exp B 每批 56 Expert + 8 CF。每批 Episode 全局唯一，每个 CF Fork 最多一次。事件权重先选事件桶，再在该桶按 Episode、Operation、Window 分层抽样。自然 CF 使用整池的事件优先分层，行数和窗口数不进入事件权重。',
       '',
       table(['方案','池','单位','候选分母','覆盖','零曝光','抽样重复率','非零曝光 P50 / P95 / Max'],
         [[r['scenario'],r['group'],r['unit'],num(r['eligible']),num(r['covered']),rate(r['zero_ratio']),
           rate(r['repeat_ratio']),triple(r)] for r in pts if r['group'] in ('expert','cf') and
           not (r['scenario']=='Exp_A' and r['group']=='cf')]),'',
       '重复率以 1 − 实际覆盖的唯一物理条目数 / 该池抽样次数计。零曝光以整个候选池为分母，P50、P95、Max 只统计非零。物理窗口按 (row, t, valid_length) 去重。同一 Episode 或 Fork 可横跨 CF 类别，分类覆盖不可相加。自然与 40/40/20 两种 CF 内部比例仍为待选项。',
       '',
       md(out/'sampling_exact_budgets.csv')+' · '+md(out/'sampling_exposure_distributions.csv')+' · '+md(out/'sampling_event_exposure.csv'),
       '',
       '## 5. 交接','',
       '后续 RH16 与 Oracle Event-stop 独立评测，继续使用 Resync Observation Runtime。本轮不执行评测与训练。尾窗、Recovery、选定前的清洗与增强候选由 v1 Manifest 保留。',
       '',
       md(out/'manifest.json')+' · '+md(out/'manifest.sha256')+' · '+md(V1/'manifest.json')]
    report=out/'V2_Event_Phase1_Final_v1.1_复核与配方.md'
    report.write_text('\n'.join(text)+'\n')
    workspace=Path(__file__).resolve().parent
    scripts=[*workspace.glob('v2_event_prescription_*.py'),workspace/'v2_event_final_paths.py',
             workspace/'v2_event_final_runtime.py',workspace/'wan_v2_event_contract.py']
    artifacts={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix in ('.csv','.gz','.json','.jsonl','.yaml','.md')
               and p.name!='manifest.json'}
    manifest=dict(version='V2-Event Phase 1 Final v1.1',scope='LIBERO-10 Train, Canonical Resync / verified Quality CF',
      git_base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      inherited={'phase1_final_v1':{'path':str(V1/'manifest.json'),'sha256':stage_hash},
                 'canonical_resync_expert_v1':{'path':str(RESYNC/'manifest.json'),'sha256':digest(RESYNC/'manifest.json')}},
      frozen={'valid_length':16,'tail_ratio':0,'recovery_ratio':0,'reset_ratio':0,'complex_path_cleanup':False,
              'expert_raw_ratio':.85,'expert_light_ratio':.15,'cf_raw_ratio':1.0,'exp_a_global_sources':[64,0],
              'exp_b_global_sources':[56,8],'cf_internal_mode':None,'budget':512000},
      source_and_cardinality=counts,files=artifacts,scripts={str(p):digest(p) for p in sorted(scripts)},
      physics_forward_only=True,test_accessed=False,validation_rollout=False,optimizer_updates=0,training_started=False)
    p=out/'manifest.json'
    p.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    sha=digest(p)
    (out/'manifest.sha256').write_text(f'{sha}  manifest.json\n')
    assert all(digest(out/name)==h for name,h in manifest['files'].items())
    print(f'verified {len(artifacts)} artifacts; manifest SHA-256 {sha}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
