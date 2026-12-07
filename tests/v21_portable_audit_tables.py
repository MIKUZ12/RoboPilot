"""Generate de-duplicated Train coverage for candidate and archival intent layers."""
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np

from v21_portable_finalize_index import get_geometry, open_db
from v21_portable_intent_audit import BASE_DIR, REV
from v21_pre_audit_motion import lines, count_true


def csv_out(out,name,rows):
    if not rows:return
    g=gzip.open if name.endswith('.gz') else open
    extra={'encoding':'utf-8-sig'} if not name.endswith('.gz') else {'encoding':'utf-8'}
    with g(out/name,'wt',newline='',**extra) as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)


def write(out,name,d):
    (out/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def table1(out,db):
    m=defaultdict(Counter); stats=defaultdict(set)
    qq="""SELECT e.source,h.actuator_candidate,h.previous_strict_mode,h.rowid,h.t,h.original_op FROM historical_window h JOIN episode e ON e.id=h.rowid"""
    for src,mode,old,row,t,op in db.execute(qq):
        m[src,old or 'Legacy',mode or 'UNKNOWN']['windows']+=1
        stats[src,old or 'Legacy',mode or 'UNKNOWN'].add((row,op))
    rows=[]
    for (src,old,mode),a in sorted(m.items()):
        k=(src,old,mode)
        rows.append(dict(source=src,previous_v21=old,independent_actuator_compatibility=mode,
           independent_operation_labels=len(stats[k]),physical_windows=a['windows']))
    csv_out(out,'01_基线_Mode_新旧映射.csv',rows)
    csv_out(out,'01b_剩余Legacy_历史证据.csv',list(csv.DictReader((REV/'剩余Legacy_证据明细.csv').open(encoding='utf-8-sig'))))
    counts=dict()
    for s in ('expert','cf'):
        counts[s]={str(k):int(n) for k,n in db.execute("""SELECT h.actuator_candidate,COUNT(*) FROM historical_window h JOIN episode e
            ON e.id=h.rowid WHERE e.source=? GROUP BY 1""",(s,))}
    return counts


def coverage(out,db):
    allops=defaultdict(list);alllocal=defaultdict(list);base=defaultdict(set)
    for row,rec in db.execute('SELECT rowid,record FROM operation'):
        allops[row].append(json.loads(rec))
    for rid,src,mode,L,u,v,scope,parent in db.execute('SELECT * FROM local_start_span'):
        alllocal[rid].append((mode,L,u,v,scope))
    for rid,t in db.execute('SELECT rowid,t FROM historical_window'):base[rid].add(t)
    detailed=defaultdict(Counter); modes=defaultdict(Counter); qual=defaultdict(Counter)
    move_endpoints=defaultdict(Counter); sums=defaultdict(Counter)
    anchor_by_scope=defaultdict(set);forks=defaultdict(set)
    extra_tail=defaultdict(set); hist_uncovered_origin=Counter()
    all_legacy_notes=defaultdict(Counter)
    for rid,src,task,demo,rr in db.execute('SELECT id,source,task,episode,record FROM episode ORDER BY id'):
        row=json.loads(rr)
        q,a,xyz,uv,ok,kp=get_geometry(row)
        n=len(a)
        idx=np.arange(max(0,n-15)); w_ok=(count_true(~ok,idx,idx+17)==0)&kp[idx]
        legal=set(np.flatnonzero(w_ok));pref=np.r_[0,w_ok.cumsum()]
        baseline=base[rid]
        per_expression=defaultdict(set);per_origin=defaultdict(set);per_group=defaultdict(set);per_lv=defaultdict(set)
        qstep=np.linalg.norm(np.diff(xyz,axis=0),axis=1)*20
        candidate_all=set(); history_all=set()
        for d in allops[rid]:
            start,end=d['start'],d['end']; mode=d['mode'] or 'UNKNOWN'
            cl=d['expression']; origin=d['origin']
            scope='historical' if origin=='historical' else 'new_validated_evidence' if origin in (
               'visual_fixture_rotate','fixture_detach_candidate','same_target_retry_overlay') else 'raw_proposal'
            obj=d['object'] or 'unbound'
            k=(src,scope,task,obj,cl)
            span=legal.intersection(range(start,end-15)) if d['dense_path_valid'] else set()
            detailed[k]['operations']+=1; detailed[k]['conditional_16']+=len(span)*(2 if cl=='BOTH' else 1)
            per_expression[k].update(span)
            mk=(src,scope,mode,cl)
            modes[mk]['operations']+=1;per_group[mk].update(span)
            per_origin[src,scope,cl].update(span)
            qual[src,scope,cl]['operations']+=1
            if scope=='historical':history_all.update(span)
            if scope=='new_validated_evidence':candidate_all.update(span)
            if mode in ('MOVE_OPEN','MOVE_CLOSED') and d.get('motion'):
                move_endpoints[src,scope,mode,d['motion']['terminal_behavior'],end-start if end-start in (16,32,48,64) else 'other_length']['operations']+=1
            if cl=='UNKNOWN' and scope=='historical':
                old_aux=(d['expression_reason'],mode)
                hist_uncovered_origin[src,old_aux]+=1
        for k,ts in per_expression.items():
            detailed[k].update(physical_16=len(ts),episodes=1,baseline_16=len(ts&baseline))
            if row.get('fork_hash'):forks[k].add(row['fork_hash'])
        for k,ts in per_group.items():modes[k].update(physical_16=len(ts),episodes=1)
        for k,ts in per_origin.items():qual[k].update(physical_16=len(ts),episodes=1,baseline_16=len(ts&baseline))
        localset=set()
        for mode,L,u,v,scope in alllocal[rid]:
            key=(src,scope,mode,L)
            ops=np.arange(u,v)
            w=np.sum(pref[ops+L-15]-pref[ops])
            anchor_by_scope[key].add(rid)
            sums[key].update(operations=v-u,conditional_16=int(w))
            per_lv[key].update(legal.intersection(range(u,v+L-16)))
            localset.update(per_lv[key])
            if mode in ('MOVE_OPEN','MOVE_CLOSED'):
                ss=qstep[ops[:,None]+np.arange(L)]
                med=np.median(ss,axis=1)
                recent=ss[:,-5:]
                slope=((np.arange(5)-2)*recent).sum(1)
                slow=(med>0)&(ss[:,-1]<=.5*med)&(slope<0)
                move_endpoints[src,scope,mode,'low_terminal_speed_with_deceleration',L]['operations']+=int(slow.sum())
                move_endpoints[src,scope,mode,'continuing_motion_or_inconclusive',L]['operations']+=int((~slow).sum())
        for k,ts in per_lv.items():sums[k].update(physical_16=len(ts),in_final_v11_baseline=len(ts&baseline))
        all_legacy_notes[src].update(existing=len(baseline),local_physical_unique=len(localset),local_outside_baseline=len(localset-baseline),
                                    new_evidence_physical=len(candidate_all),new_evidence_outside_baseline=len(candidate_all-baseline),
                                    reference_physical=len(history_all&baseline))
    details=[dict(source=k[0],scope=k[1],task=k[2],object=k[3],expression=k[4],**a,forks=len(forks[k])) for k,a in sorted(detailed.items())]
    csv_out(out,'02_路径和文本按Task和Object覆盖.csv',details)
    csv_out(out,'02b_区分证据层的线索覆盖.csv',[dict(source=k[0],scope=k[1],expression=k[2],**a) for k,a in sorted(qual.items())])
    csv_out(out,'01c_模式与线索候选.csv',[dict(source=k[0],scope=k[1],mode=k[2],expression=k[3],**a) for k,a in sorted(modes.items())])
    csv_out(out,'04_局部多尺度.csv',[dict(source=k[0],scope=k[1],mode=k[2],steps=k[3],**a,episodes=len(anchor_by_scope[k])) for k,a in sorted(sums.items())])
    csv_out(out,'04b_MOVE终点统计.csv',[dict(source=k[0],scope=k[1],mode=k[2],last_speed_case=k[3],steps=k[4],**a)
             for k,a in sorted(move_endpoints.items(),key=lambda z:str(z[0]))])
    return {s:dict(k) for s,k in all_legacy_notes.items()},[dict(source=k[0],scope=k[1],expression=k[2],**a) for k,a in sorted(qual.items())]


def retry(out,db):
    rs=[z for x in lines(out/'retry.jsonl.gz') for z in x['data']]
    result=[]; details=[]
    for src in ('expert','cf'):
        before=[x for x in rs if x['source']==src]; sections={'raw_close_reopen_reclose':before,
             'first_failed_or_unverified_aux':[x for x in before if x['first_failure_aux']],
             'verified_same_target_valid_grasp_aux':[x for x in before if x['confirmed_single_intent']],
             'intent_seam_proposed':[x for x in before if x.get('intent_path')]}
        for name,r in sections.items():
            win={(o['row'],t) for o in r for t in o['available_16step_windows']}
            seen={(rid,t) for rid,t in db.execute('SELECT rowid,t FROM historical_window') if (rid,t) in win}
            result.append(dict(source=src,tier=name,candidate_groups=len(r),episodes=len({o['row'] for o in r}),
                physically_unique_full_16=len(win),already_baseline=len(seen),outside_baseline=len(win-seen)))
        for x in before:
            details.append(dict(source=src,row=x['row'],task=x['task'],episode=x['episode'],start=x['start'],end=x['end'],
              first_close=x['first_close'],reopen=x['first_reopen'],final_close=x['next_close'],
              candidate_same_target=x['same_target_aux'],confirmed_single_intent=x['confirmed_single_intent'],
              seam=x.get('seam'),seam_gap_px=x.get('seam_gap_px'),seam_gap_m=x.get('seam_gap_m')))
    csv_out(out,'03_同目标重试覆盖.csv',result)
    csv_out(out,'03b_重试逐段证据.csv',details)
    fails=defaultdict(Counter)
    for x in lines(out/'failures.jsonl.gz'):
        for o in x['data']:fails[o['source']][o['quality'],o['reason']]+=1
    csv_out(out,'03c_历史失败无法确认及Recovery索引统计.csv',
        [dict(source=s,quality=q,archive_reason=r,operations=n) for s,d in fails.items() for (q,r),n in sorted(d.items())])
    return result


def boundaries(out,db):
    summary=[z['data'] for z in lines(out/'summary.jsonl.gz')]
    keys=('frames','actions','complete_possible','projectable_possible','full_existing','artificial_candidates','artificial_covered_existing',
          'artificial_covered_local','real_crossing_candidates','real_crossing_raw_unadmitted')
    roll=[dict(source=s,episodes=len(rr),**{k:sum(x[k] for x in rr) for k in keys})
          for s in ('expert','cf') for rr in [[a for a in summary if a['source']==s]]]
    csv_out(out,'04c_边界及原始记录.csv',roll)
    from v21_build_operations import V1
    confirmed={x['row']:{ev['t'] for ev in x['events'] if ev['event'] in
               ('GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD','GOAL_COMPLETE_FREE')}
               for x in lines(V1/'episodes.jsonl')}
    inferred={x['row']:{ev['t'] for ev in x['data']} for x in lines(out/'events.jsonl.gz')}
    local_bounds=defaultdict(list); history=defaultdict(set)
    for rid,L,u,v in db.execute('SELECT rowid,steps,u,v FROM local_start_span'):
        local_bounds[rid].append((L,u,v))
    for rid,t in db.execute('SELECT rowid,t FROM historical_window'):
        history[rid].add(t)
    exact=defaultdict(Counter)
    for z in summary:
        rid=z['row']; n=z['complete_possible']
        def crossing(cuts):
            return {t for c in cuts for t in range(max(0,c-15),min(c,n))}
        real=crossing(confirmed[rid]); proxy=crossing(inferred[rid])
        avoid=real|proxy; b=history[rid]
        art=set();local=set()
        for L,u,v in local_bounds[rid]:
            local.update(range(u,min(n,v+L-16)))
            for c in range(u+L,v+L):
                if c not in confirmed[rid] and c not in inferred[rid]:
                    art.update(range(max(0,c-15),min(c,n)))
        art-=avoid
        exact[z['source']].update(historical_confirmed_crossing=len(real),inferred_only_crossing=len(proxy-real),
             historical_confirmed_crossing_baseline=len(real&b),artificial_unique_starts=len(art),
             artificial_with_local_option_geometry_candidates=len(art&local),
             artificial_with_old_full_window=len(art&b),artificial_with_local_but_no_old_full=len((art&local)-b))
    csv_out(out,'04f_区分真实和候选边界.csv',[dict(source=k,**x) for k,x in exact.items()])
    d=defaultdict(set);cs=Counter();short=Counter()
    for x in lines(out/'tails.jsonl.gz'):
        for r in x['data']:
            h=x['source'],r['origin'],r['mode'] or 'UNKNOWN',r['valid_length']
            d[h].add((r['row'],r['t'],r['valid_length']));cs[h]+=1
    for r in lines(out/'additional_isolated_fixture_tails.jsonl.gz'):
        k='expert',r['origin'],r['mode'],r['valid_length']
        d[k].add((r['row'],r['t'],r['valid_length']));cs[k]+=1
    for x in summary:
        for k,v in x['unsupported_short_starts'].items():short[x['source'],int(k)]+=v
    t=[dict(source=k[0],evidence=k[1],mode=k[2],physical_steps=k[3],conditioned=cs[k],physical=len(v),admitted_to_training=0)
       for k,v in sorted(d.items())]
    csv_out(out,'04d_操作尾窗.csv',t)
    csv_out(out,'04e_未启用短窗计数.csv',[dict(source=s,steps=k,operation_start_candidates=v) for (s,k),v in sorted(short.items())])
    return roll,t


def reverse(out):
    p=BASE_DIR/'reverse_pilot/verified_pools.json'; data=json.loads(p.read_text())
    raw=json.loads((BASE_DIR/'reverse_pilot/pilot_manifest.json').read_text())
    possible=[z for x in lines(out/'reverse.jsonl.gz') for z in x['data']]
    report=[]
    for src in ('expert','cf'):
        for mode in ('MOVE_OPEN','MOVE_CLOSED'):
            for lo in (32,64,96,128):
                s=[z for z in possible if z['source']==src and z['mode']==mode and z['steps']>=lo]
                report.append(dict(source=src,mode_hypothesis=mode,minimum_steps=lo,geometry_candidates=len(s),
                 independent_episodes=len({x['row'] for x in s}),tasks=len({x['task'] for x in s}),
                 potential_16_real_transition_windows=sum(x['steps']-15 for x in s),
                 note='archived_forward_motion_geometry_not_certified_reversible'))
    csv_out(out,'05_Reverse长轨迹几何候选.csv',report)
    pilot=[]
    for k in ('R1','R2','R3','R4'):
        ar=[r for r in raw['attempts'] if r['kind']==k]
        ok=[r for r in data['D6'] if r['kind']==k]
        pilot.append(dict(kind=k,attempts=len(ar),verified_branches=len(ok),independent_episodes=len({(x['task'],x['episode']) for x in ok}),
            min_actual_steps=min((a['operation'][1]-a['operation'][0] for a in ok),default=0),
            max_actual_steps=max((a['operation'][1]-a['operation'][0] for a in ok),default=0),
            scoped_16step_windows=sum(max(0,a['operation'][1]-a['operation'][0]-15) for a in ok),
            D7_pairs=sum(r['kind']==k for r in data['D7'])))
    csv_out(out,'05b_已有Reverse真实采集.csv',pilot)
    write(out,'05c_已有Reverse指纹.json',dict(manifest=str(p),branches=data['D6'],pairs_manifest=data['source']))
    return report,pilot


def baseline(out,db,coverage_totals):
    b=[]
    for s in ('expert','cf'):
        x=coverage_totals[s]
        changed=db.execute("""SELECT count(*) FROM historical_window h JOIN episode e ON e.id=h.rowid
            WHERE e.source=? AND h.actuator_candidate IS NOT h.previous_strict_mode""",(s,)).fetchone()[0]
        no_mode=db.execute("""SELECT count(*) FROM historical_window h JOIN episode e ON e.id=h.rowid
            WHERE e.source=? AND actuator_candidate IS NULL""",(s,)).fetchone()[0]
        b.append(dict(source=s,old_baseline=x['existing'],kept=x['existing'],actually_dropped=0,diff_candidate_semantic_label=changed,
            actuator_only_indeterminate=no_mode,raw_local_16_outside_baseline=x['local_outside_baseline'],
            vetted_candidate_overlay_outside_baseline=x['new_evidence_outside_baseline']))
    csv_out(out,'06_基线16步窗口留存.csv',b)
    with gzip.open(out/'06b_逐窗基线来源与候选标注.csv.gz','wt',newline='',encoding='utf-8') as f:
        c=db.execute("""SELECT e.source,e.task,e.episode,h.* FROM historical_window h JOIN episode e ON e.id=h.rowid ORDER BY e.source,e.task,e.episode,h.t""")
        w=csv.writer(f);w.writerow([x[0] for x in c.description]);w.writerows(c)
    return b


def main(out):
    with open_db(out) as db:
        m=table1(out,db)
        cov,types=coverage(out,db)
        r=retry(out,db)
        b,t=boundaries(out,db)
        rp,rv=reverse(out)
        keep=baseline(out,db,cov)
    write(out,'coverage_summary.json',dict(baseline_mode=m,coverage=cov,expression=types,retry=r,boundaries=b,
         tail=t,reverse_pilot=rv,baseline=keep))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
