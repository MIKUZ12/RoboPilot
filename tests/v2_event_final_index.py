"""Produce auditable, non-overwriting V2-Event release indexes and summary tables."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from v2_canonical_resync import digest
from v2_event_data import ADMIT, BITS
from v2_event_final_build import INDEX, PHASE1, RESYNC, VERSION, MOTION_KEYS, dump, lines
from v2_event_final_sampler import EventBalancedSampler
from v2_event_final_paths import local_revisits, norm


def write(path, rows):
    rows=list(rows)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def stream(path):
    with gzip.open(path,'rt') as f:
        yield from csv.DictReader(f)


def pool(o):
    if o['quality']=='verified_recovery':
        return 'reset' if o['operation']=='RESET' else 'recovery'
    return o['source'] if o['quality'] in ADMIT else 'isolated'


def ready(o):
    return bool(o['full_windows'] or any(o['tail_candidates'].values()))


def cf_pairs(out,ops):
    groups=defaultdict(list)
    for o in ops.values():
        if (o['source']=='cf' and o['start']==0 and o['full_windows']
                and o['full_windows'][0][0]==0 and o['prefix_uv'] is not None):
            groups[o['task'],o['context'],o['fork_hash'],o['initial_fingerprint']].append(o)
    with (PHASE1/'same_fork_pairs.csv').open(encoding='utf-8-sig') as f:
        historical={(int(r['task']),r['fork_hash'],*sorted((int(r['episode_a']),int(r['episode_b']))))
                    for r in csv.DictReader(f) if r['valid_pair']=='True'}
    assert len(historical)==62
    rows=[]
    for (task,context,fork,fp),branches in sorted(groups.items()):
        for a,b in combinations(branches,2):
            assert a['episode']!=b['episode']
            pair=(task,fork,*sorted((a['episode'],b['episode'])))
            ax,bx=np.asarray(a['prefix_xyz']),np.asarray(b['prefix_xyz'])
            au,bu=np.asarray(a['prefix_uv']),np.asarray(b['prefix_uv'])
            xdiff=float(norm(ax-bx).max());udiff=float(norm(au-bu).max())
            enddiff=float(norm(np.asarray(a['path'][-1])-b['path'][-1]))
            obj_change=bool(a['object'] and b['object'] and a['object']!=b['object'])
            separated=bool(xdiff>=.035 and udiff>=6.)
            if not separated and not obj_change:
                category='not_distinguishable'
            elif obj_change:
                category='different_object'
            elif enddiff>=6.:
                category='different_endpoint'
            else:
                category='same_target_different_route' if a['object'] else 'free_motion_different_route'
            rows.append(dict(task=task,context=context,fork_hash=fork,fingerprint=fp,
                             a=a['id'],b=b['id'],episode_a=a['episode'],episode_b=b['episode'],
                             object_a=a['object'],object_b=b['object'],separation_cm=100*xdiff,
                             separation_px=udiff,path_endpoint_gap_px=enddiff,category=category,
                             strictly_admitted=bool(separated or obj_change),history_62=pair in historical,
                             path_variant='raw'))
    write(out/'quality_cf_pairs.csv',rows)
    by_key={(r['task'],r['fork_hash'],*sorted((r['episode_a'],r['episode_b']))):r for r in rows}
    hist=[dict(task=k[0],fork_hash=k[1],episode_a=k[2],episode_b=k[3],
               retained=bool(by_key.get(k,{}).get('strictly_admitted')),
               reason='two_identical_anchors_and_distinct_qualified_raw_intents' if by_key.get(k,{}).get('strictly_admitted')
               else 'no_longer_distinguishable' if k in by_key else 'branch_no_longer_qualifies_at_fork_start') for k in sorted(historical)]
    write(out/'cf_historical_62.csv',hist)
    return len([r for r in rows if r['strictly_admitted']]),sum(x['retained'] for x in hist),dict(
        Counter(r['category'] for r in rows if r['strictly_admitted']))


def metric_sensitivity(out,ops,wrows):
    keys=('reversals','reverse_fraction','speed_jump_m','attitude_peak_rad')
    refs=defaultdict(list);cfs=defaultdict(list)
    trajectories=defaultdict(list)
    for o in ops.values():
        if pool(o)=='expert' and o['full_windows']:
            trajectories[o['motion_stratum'],o['operation']].append(o)
    for w in wrows:
        if w['valid_length']!='16' or w['reasons']:
            continue
        o=ops[w['operation_id']]
        if pool(o) not in ('expert','cf'): continue
        focus='held' if w['held_start']=='1' else 'free'
        row=np.asarray([float(w[k]) for k in keys])
        if pool(o)=='expert':
            refs[focus,o['operation']].append(row)
            refs[focus,'*'].append(row)
        else:
            cfs[focus,o['operation']].append((w['window_id'],o,row))
    rows=[]; examples=[]
    for (hold,kind),items in sorted(cfs.items()):
        ref=refs[hold,kind]
        scope=kind
        if len(ref)<100:
            ref=refs[hold,'*'];scope='all_operations_matching_held'
        if not ref:
            rows.append(dict(stratum=hold,operation=kind,cf_windows=len(items),reference_count=0))
            continue
        values=np.asarray([t[-1] for t in items])
        for pct in (95.,97.5,99.):
            limit=np.percentile(ref,pct,axis=0)
            excess=(values>limit).sum(1)>=2
            rows.append(dict(stratum=hold,operation=kind,reference_scope=scope,reference_count=len(ref),
                             percentile=pct,cf_windows=len(items),flagged_if_two_exceed=int(excess.sum()),
                             **dict(zip(keys,limit.tolist(),strict=True))))
            used=set()
            for j in np.flatnonzero(excess):
                wid,op,v=items[j]
                if len(used)>=3:break
                if op['id'] in used:continue
                used.add(op['id'])
                examples.append(dict(stratum=hold,operation=kind,pct=pct,window_id=wid,task=op['task'],
                                     episode=op['episode'],operation_id=op['id'],screen='recheck_before_dropping',
                                     **dict(zip(keys,v.tolist(),strict=True))))
    write(out/'cf_kinematic_sensitivity.csv',rows)
    write(out/'cf_threshold_review_cases.csv',examples)
    return len(rows)


def summarize_paths(out,ops):
    quality,clean,aug=[],[],[]
    for p in lines(out/'paths.jsonl.gz'):
        kw={'operation_id':p['operation_id']}
        op=ops[p['operation_id']]
        kw.update(source=op['source'],task=op['task'],object=op['object'],operation=op['operation'],pool=pool(op),
                  any_window=ready(op))
        audit=p['audit']
        raw=np.asarray(p['raw_dense'],dtype=float)
        quality.append(kw | {k:v for k,v in audit.items() if k not in ('crossings','classes')} |
                       audit.get('classes',{}) |
                       {'local_revisits':local_revisits(raw),
                        'valid_projection':bool(np.isfinite(raw).all()),
                        'max_out_of_rgb_px':float(np.maximum.reduce((np.zeros_like(raw),-raw,raw-127)).max())
                        if np.isfinite(raw).all() else None,
                        'expanded_range_ok':op['path_valid']})
        for eps,a in p.get('cleanup',{}).items():
            clean.append(kw|{'px':eps,'intervals':len(a['intervals'])}|{k:v for k,v in a.items() if k!='intervals'})
        for amp,a in p.get('augmentation_audit',{}).items():
            aug.append(kw|{'amplitude':amp}|a)
    write(out/'path_quality.csv',quality);write(out/'path_cleanup.csv',clean);write(out/'path_augmentation.csv',aug)
    result={}
    for source in ('expert','cf'):
        scope=[q for q in quality if q['pool']==source and q['any_window']]
        cs=[q for q in clean if q['pool']==source and q['any_window']]
        pa=[q for q in aug if q['pool']==source and q['any_window']]
        result[source]=dict(operations=len(scope),self_crossing_ops=sum(bool(q.get('self_intersections')) for q in scope),
                            folded_ops=sum(bool(q.get('folds')) for q in scope),
                            local_return_ops=sum(bool(q.get('local_revisits')) for q in scope),
                            ambiguous_ops=sum(bool(q.get('ambiguous_path')) for q in scope),
                            cleanup={a:dict(changed=sum(bool(q['intervals']) for q in cs if q['px']==a),
                                crossings_removed=sum(q['removed_crossings'] for q in cs if q['px']==a),
                                folds_removed=sum(q['removed_folds'] for q in cs if q['px']==a),
                                largest_deviation_px=max((q['peak_px'] for q in cs if q['px']==a),default=0))
                                for a in ('1','2','3','4')},
                            augmentation={a:dict(status=Counter(q['status'] for q in pa if q['amplitude']==a),
                                actual_p50_p95_max_px=np.quantile([q['peak_px'] for q in pa if q['amplitude']==a],
                                                                 [0.5,0.95,1.]).tolist()) for a in ('1','3','6')})
    return result


def exposure(out,samples,tail_pass):
    weights={name:1. for name in (*BITS,'Other')}
    balanced=dict(Approach=1.,Alignment=1.,Grasp=2.,Lift=2.,Transport=1.,**{'Place Alignment':1.5},
                  Release=2.,Handoff=1.5,Other=.75)
    result=[];events=[]
    variants={p['operation_id']:(bool(p.get('recommended_candidate_px')),
              '3' in p.get('augmentation',{}),'6' in p.get('augmentation',{})) for p in lines(out/'paths.jsonl.gz')}
    settings=[(.125,0.,0.,weights),(.25,0.,0.,weights),(.125,.05,0.,balanced),(.25,.05,0.,balanced),
              (.125,.05,.10,balanced),(.25,.05,.10,balanced)]
    for cf,recovery,tail,wt in settings:
        effective=tail if tail_pass else 0.
        eligible=[s for s in samples if s['pool'] in ('expert','cf','recovery') and (effective or s['length']==16)]
        sampler=EventBalancedSampler(eligible,20261206)
        used=Counter();counts=Counter();bs=Counter();eps=defaultdict(set); forks=set()
        realized=Counter()
        sketch_rng=np.random.default_rng(20261207)
        for _ in range(256): # 16,384 deterministic trials per setting. Project linearly per 100k.
            batch=sampler.draw(64,{'expert':1-cf-recovery,'cf':cf,'recovery':recovery},wt,effective)
            for w in batch:
                used[w['row'],w['t'],w['length']]+=1
                counts[w['pool'],w['length']]+=1
                bs[w['pool'],w['bucket']]+=1
                eps[w['pool']].add(w['row'])
                clean,light,medium=variants[w['operation_id']]
                proposed=sketch_rng.choice(3,p=(.6,.3,.1))
                actual=('light' if proposed==1 and light else 'medium' if proposed==2 and medium
                        else 'clean_base' if clean else 'raw_base')
                realized[actual]+=1
                if w['fork_hash']:
                    forks.add((w['task'],w['context'],w['fork_hash']))
        n=sum(used.values());d=len(used)
        identifier=len(result)
        result.append(dict(scenario=identifier,requested_cf=cf,recovery=recovery,requested_tail=tail,
                           evaluated_tail=effective,event_profile='critical_events' if wt is balanced else 'uniform',
                           draws=n,expected_cf_per_100k=100000*sum(v for (p,_),v in counts.items() if p=='cf')/n,
                           expected_recovery_per_100k=100000*sum(v for (p,_),v in counts.items() if p=='recovery')/n,
                           expected_tail_per_100k=100000*sum(v for (_,l),v in counts.items() if l!=16)/n,
                           expert_episodes=len(eps['expert']),cf_episodes=len(eps['cf']),
                           recovery_episodes=len(eps['recovery']),distinct_forks=len(forks),
                           distinct_physical_windows=d,repeat_rate=1-d/n,maximum_single_window_exposure=max(used.values()),
                           path_candidate_ratio='60:30:10',
                           **{f'realized_{k}_per_100k':100000*realized[k]/n for k in ('raw_base','clean_base','light','medium')}))
        events.extend(dict(scenario=identifier,pool=p,event=b,draws=v,expected_per_100k=100000*v/n)
                      for (p,b),v in sorted(bs.items()))
    write(out/'sampling_scenarios.csv',result);write(out/'sampling_event_exposure.csv',events)
    return result


def index(out):
    ops={o['id']:o for o in lines(out/'operations.jsonl')}
    episodes={e['row']:e for e in lines(out/'episodes.jsonl')}
    assert len(episodes)==3841
    assert sum(e['frames'] for e in episodes.values() if e['source']=='expert')==121805
    assert sum(e['frames']-1 for e in episodes.values() if e['source']=='expert')==121363
    runtime=json.loads((out/'runtime_status.json').read_text())
    engineering=json.loads((out/'engineering.json').read_text())
    tail_pass=all(runtime.get(k,False) for k in ('GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD','exact_dynamics')) and all(
        engineering.get(k,False) for k in ('exact_prefix','v2_full_historical_input_and_loss_equal','real_v2_gradient_isolation_8'))
    mixed=json.loads((out/'mixed_batch_engineering.json').read_text())
    tail_pass=tail_pass and mixed['passed']
    ordinary={}; recover=defaultdict(set)
    indexes=defaultdict(list); samples=[]
    for op in ops.values():
        p=pool(op)
        assert not ready(op) or p!='isolated'
        if not ready(op):continue
        assert op['steps']>=4 and op['path_valid'] and op['path'] is not None
        for length,windows in [(16,op['full_windows']),*((int(k),v) for k,v in op['tail_candidates'].items())]:
            for t,bucket,st,ft in windows:
                assert (op['start']<=t<t+length<=op['end'] and (length==16 or t+length==op['end']))
                if length==16 and p in ('expert','cf'):
                    assert (op['row'],t) not in ordinary
                    ordinary[op['row'],t]=op
                if p in ('recovery','reset'):
                    recover[p,length].add((op['row'],t,length))
                stop_event=(op.get('event') or {}).get('event') if length<16 else None
                oracle_ready=bool(tail_pass and p in ('expert','cf') and stop_event and runtime.get(stop_event,False))
                s=dict(row=op['row'],t=t,length=length,bucket=bucket,start_mask=st,future_mask=ft,pool=p,
                       operation_id=op['id'],task=op['task'],object=op['object'],source=op['source'],
                       fork_hash=op['fork_hash'],context=op['context'],stop_event=stop_event,
                       oracle_tail_engineering_ready=oracle_ready)
                indexes[p,length].append(s)
                samples.append(s)
    for (p,length),wins in indexes.items():
        with gzip.open(out/f'{p}_{length:02d}_index.jsonl.gz','wt',compresslevel=3) as fw:
            for s in wins:
                dump(fw,s | {'eligible_in_normal_candidate':length==16 and p in ('expert','cf'),
                             'human_recipe_pending':True})
    baseline={(o['row'],w[0]):o for o in lines(RESYNC/'full16_candidate_index.jsonl.gz') for w in o['windows']}
    assert len(baseline)==77334
    normal_exp={k:o for k,o in ordinary.items() if o['source']=='expert'}
    union=sorted(baseline.keys()|normal_exp.keys())
    blocked={}
    physical_states=defaultdict(Counter)
    grouped_states=defaultdict(Counter)
    qual_cf=defaultdict(Counter); directions=Counter()
    cf_sets=defaultdict(lambda:defaultdict(set))
    sample_lookup={(s['operation_id'],s['t'],s['length']):s for s in samples}
    for w in stream(out/'windows.csv.gz'):
        op=ops[w['operation_id']];t=int(w['t'])
        if op['source']=='expert' and not op.get('auxiliary') and (op['row'],t) in baseline:
            blocked[op['row'],t]=w
        if w['reasons']:
            continue
        key=(w['operation_id'],t,int(w['valid_length']))
        assert key in sample_lookup
        s=sample_lookup[key]
        fields=('held_start','low_held_start','closed_unstable_start','open_not_detached_start','handoff_start')
        c=physical_states[pool(op),op['source'],s['length']]
        f=grouped_states[pool(op),op['source'],op['task'],op['object'],op['operation'],s['length']]
        for name in fields:
            c[name]+=int(w[name]); f[name]+=int(w[name])
        c['windows']+=1; f['windows']+=1
    write(out/'critical_states.csv',[dict(pool=k[0],source=k[1],valid_length=k[2],**c) for k,c in sorted(physical_states.items())])
    write(out/'critical_states_by_task_object.csv',[dict(pool=k[0],source=k[1],task=k[2],object=k[3],operation=k[4],
                                                        valid_length=k[5],**c)
                                                    for k,c in sorted(grouped_states.items(),key=lambda p:str(p[0]))])
    def tag(o):
        return tuple(o[k] for k in ('operation','object','terminal')) if o else ()
    changes=Counter();compare=[]
    for k in union:
        old,new=baseline.get(k),normal_exp.get(k)
        reason=blocked.get(k,{})
        delta=('retained' if tag(old)==tag(new) else 'semantics_changed') if old and new else 'added' if new else 'removed'
        label=(reason.get('reasons') or ('new_boundary_too_close' if reason.get('valid_length','16')!='16' else 'not_qualified')) if delta=='removed' else (
            'now_admitted_in_final_intent' if delta=='added' else 'final_operation_semantics' if delta=='semantics_changed' else '')
        if delta=='removed' and reason.get('valid_length','16')!='16':
            label='crosses_final_operation_boundary;'+label
        changes[delta]+=1
        o=new or old
        compare.append(dict(row=k[0],t=k[1],task=o['task'],episode=o['episode'],status=delta,reason=label,
                            baseline_operation=old['id'] if old else None,final_operation=new['id'] if new else None,
                            old_intent='/'.join(map(str,tag(old))),new_intent='/'.join(map(str,tag(new)))))
    write(out/'resync_77334_window_diff.csv',compare)
    categories=defaultdict(list)
    for s in samples:
        for scope,tagset in [('primary',[s['bucket']]),('start',[k for k,v in BITS.items() if s['start_mask'] & v]),
                             ('future',[k for k,v in BITS.items() if s['future_mask'] & v])]:
            for event in tagset:
                keys=(s['pool'],s['source'],s['length'],scope,event)
                categories[keys,None,None].append(s)
                categories[keys,s['task'],s['object']].append(s)
    write(out/'event_coverage.csv',[
        dict(pool=k[0],source=k[1],valid_length=k[2],scope=k[3],event=k[4],task=t,object=o,condition_windows=len(v),
             independent_windows=len({(s['row'],s['t'],s['length']) for s in v}),
             episodes=len({s['row'] for s in v}),operations=len({s['operation_id'] for s in v}),
             tasks=len({s['task'] for s in v}),objects=len({s['object'] for s in v if s['object']}),
             forks=len({(s['task'],s['context'],s['fork_hash']) for s in v if s['fork_hash']}))
        for (k,t,o),v in sorted(categories.items(),key=lambda x:str(x[0]))])
    event_counts=Counter((e['source'],v['event']) for e in episodes.values() for v in e['events'])
    write(out/'physical_events.csv',[dict(source=s,event=e,count=n) for (s,e),n in sorted(event_counts.items())])
    review=[];groups=defaultdict(list)
    for o in ops.values():
        p=pool(o)
        groups[o['source'],o['task'],o['object'],o['operation'],p].append(o)
        review.append({k:v for k,v in o.items() if k not in ('path','full_windows','tail_candidates','prefix_xyz','prefix_uv','event','motion','reasons')}
                      | o['motion'] | dict(reasons=';'.join(o['reasons']),full=len(o['full_windows']),
                          **{f'tail{k}':len(v) for k,v in o['tail_candidates'].items()}))
    write(out/'operation_disposition.csv',review)
    write(out/'operation_coverage.csv',[
        dict(source=k[0],task=k[1],object=k[2],operation=k[3],pool=k[4],operations=len(g),
             quality_and_length_pass=sum(not set(o['reasons'])-{'invalid_projection_depth','beyond_32px'} for o in g),
             path_and_quality_pass=sum(not o['reasons'] for o in g),full_operations=sum(bool(o['full_windows']) for o in g),
             full=sum(len(o['full_windows']) for o in g),episodes=len({o['row'] for o in g if ready(o)}),
             forks=len({(o['context'],o['fork_hash']) for o in g if o['fork_hash'] and ready(o)}),
             **{f'tail{l}':sum(len(o['tail_candidates'][str(l)]) for o in g) for l in (4,8,12)})
        for k,g in sorted(groups.items(),key=lambda p:str(p[0]))])
    info={};retry=[]
    for source in ('expert','cf'):
        es=[e for e in episodes.values() if e['source']==source]
        scoped=[o for o in ops.values() if o['source']==source]
        normal=[o for o in scoped if pool(o)==source]
        qualified=[o for o in normal if not o['reasons']]
        full=[o for o in qualified if o['full_windows']]
        info[source]=dict(episodes=len(es),events=sum(len(e['events']) for e in es),operations=len(scoped),
                          quality_and_length_pass=sum(not set(o['reasons'])-{'invalid_projection_depth','beyond_32px'} for o in normal),
                          path_and_quality_pass=len(qualified),ops_with_full=len(full),
                          episodes_with_full=len({o['row'] for o in full}),
                          forks_with_full=len({(o['task'],o['context'],o['fork_hash']) for o in full if o['fork_hash']}),
                          windows=len(indexes[source,16]),tail_candidates={l:len(indexes[source,l]) for l in (4,8,12)},
                          admitted_tails=sum(s['oracle_tail_engineering_ready'] for l in (4,8,12) for s in indexes[source,l]),
                          quality=Counter(o['quality'] for o in scoped),contact_unknown_force=len(scoped))
        by_row=defaultdict(list)
        for o in scoped: by_row[o['row']].append(o)
        for e in es:
            oo=by_row[e['row']]; hist=Counter(v['event'] for v in e['events'])
            successful=[o for o in oo if o['operation']=='PICK' and o['quality']=='successful_operation']
            first=sum(o.get('previous_failure_end') is None for o in successful)
            rec=[o for o in oo if pool(o)=='recovery']
            rec_unique={(o['row'],v[0]) for o in rec for v in o['full_windows']}
            shared=rec_unique & ordinary.keys()
            retry.append(dict(source=source,task=e['task'],episode=e['episode'],row=e['row'],
                              clean_pick=len(successful),successful_without_previous_failed_attempt=first,
                              failed_grasp=hist['FAILED_GRASP'],unknown_grasp=hist['UNVERIFIED_GRASP'],
                              reset=hist['RESET_OPEN_COMPLETE'],recovery_pick=len(rec),
                              recovery_full_condition_samples=sum(len(o['full_windows']) for o in rec),
                              recovery_shared_with_clean=len(shared),recovery_physically_new=len(rec_unique-shared),
                              ops_under4=sum(o['steps']<4 for o in oo),ops4to15=sum(4<=o['steps']<16 for o in oo),
                              min_steps=min(o['steps'] for o in oo),max_steps=max(o['steps'] for o in oo)))
    for o in ops.values():
        if o['source']!='cf':continue
        cat={'successful_operation':'A_interaction','valid_motion':'B_holding_or_free_motion',
             'verified_recovery':'C_reset' if o['operation']=='RESET' else 'C_recovery',
             'failed_operation':'D_failed','unknown':'D_unknown'}[o['quality']]
        qual_cf[cat]['operations']+=1
        qual_cf[cat]['conditions_full']+=len(o['full_windows'])
        qual_cf[cat]['tails']+=sum(map(len,o['tail_candidates'].values()))
        fork=o['task'],o['context'],o['fork_hash']
        grp=cf_sets[cat]
        grp['source_episodes'].add(o['row'])
        grp['source_forks'].add(fork)
        if ready(o):
            grp['candidate_episodes'].add(o['row'])
            grp['candidate_forks'].add(fork)
        if o['full_windows']:
            qual_cf[cat]['operations_with_full']+=1
            grp['full_episodes'].add(o['row'])
            grp['full_forks'].add(fork)
            d=np.subtract(o['path'][-1],o['path'][0]);axis=int(np.argmax(np.abs(d)))
            direction='stationary_projection' if norm(d)<2 else ('left','up')[axis] if d[axis]<0 else ('right','down')[axis]
            directions[o['task'],o['object'],o['operation'],cat,direction]+=1
    write(out/'quality_cf_direction.csv',[dict(task=k[0],object=k[1],operation=k[2],category=k[3],direction=k[4],ops=n)
                                          for k,n in sorted(directions.items(),key=lambda p:str(p[0]))])
    write(out/'retry_and_short.csv',retry)
    write(out/'quality_cf_funnel.csv',[dict(category=k,**c,**{f:len(cf_sets[k][f]) for f in (
        'source_episodes','source_forks','candidate_episodes','candidate_forks','full_episodes','full_forks')})
        for k,c in sorted(qual_cf.items())])
    write(out/'data_funnel.csv',[dict(source=k,**v) for k,v in info.items()])
    pairs,kept,semantic=cf_pairs(out,ops)
    sensitivity=metric_sensitivity(out,ops,stream(out/'windows.csv.gz'))
    path_info=summarize_paths(out,ops)
    sim=exposure(out,[s for s in samples if s['length']==16 or s['oracle_tail_engineering_ready']],tail_pass)
    archive_goals=list(lines(out/'cf_native_seeded.jsonl'))
    result=dict(version=VERSION,counts=info,expert_baseline=dict(changes),paths=path_info,tail_engineering=tail_pass,
                no_privilege_stop_ready=False,training_enabled=False,cf_pairs=pairs,historical_pairs_retained=kept,
                expert_removal_reasons=Counter(r['reason'] for r in compare if r['status']=='removed'),
                tails_by_event={
                    s:dict(Counter((w['stop_event'] or '-')
                                   for l in (4,8,12) for w in indexes[s,l])) for s in ('expert','cf')
                },
                pair_semantics=semantic,cf_goal_archive=dict(probes=sum(len(r['release_probe_states']) for r in archive_goals),
                  rejected=sum(len(r['rejected_probe_frames']) for r in archive_goals),
                  predicate_true_at_boundary=sum(bool(r['native_at_end']) and all(r['native_at_end']) for r in archive_goals)),
                cf_kinematic_sensitivity_rows=sensitivity,
                retries={s:{k:sum(r[k] for r in retry if r['source']==s) for k in ('clean_pick',
                  'successful_without_previous_failed_attempt','failed_grasp','unknown_grasp','reset','recovery_pick',
                  'recovery_full_condition_samples','recovery_shared_with_clean','recovery_physically_new','ops_under4','ops4to15')}
                  for s in info},
                pool_lengths={p:{l:len(indexes[p,l]) for l in (4,8,12,16)} for p in ('expert','cf','recovery','reset')},
                independent_cross_recovery=len({(s['row'],s['t'],s['length']) for s in samples if s['pool']=='recovery'}
                                               & {(s['row'],s['t'],s['length']) for s in samples if s['pool'] in ('expert','cf')}),
                scenarios=sim)
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    index(cli.parse_args().out)
