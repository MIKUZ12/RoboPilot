"""Audit WAM-to-keypose switches. No intervention, planner queries, or score changes."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from statistics import median

from score_handoff import read_rows, write_rows
import numpy as np

CATEGORIES = {
    'S': '停滞或进展慢',
    'G': '抓空、疑似脱手或开合不对',
    'W': '错手、错物或误碰别的物体',
    'P': '接近方向或姿态偏离',
    'T': '搬运、放置或交互未达标',
    'R': '遮挡、离开视野或需要避让',
    'F': '接续或收尾，未指出明确故障',
    'U': '原因不明确',
}
TIMES = ['33', '65', '97', '129', '161–256', '257+']


def read(p):
    return json.loads(Path(p).read_text())


def codebook(p):
    if p.suffix == '.json':
        return read(p)
    annotations = {}
    for e in read_rows(p):
        why = e['reason']
        tag = e['code']
        assert tag == annotations.setdefault(why, tag)
    return annotations


def switches(info):
    blocks = info['chunks']
    assert blocks[0]['route']=='WAM'
    index = 0
    for j, b in enumerate(blocks[1:], 1):
        if b['route'] != 'KEYPOSE' or blocks[j-1]['route'] != 'WAM':
            continue
        last = j
        while last+1 < len(blocks) and blocks[last+1]['route']=='KEYPOSE':
            last += 1
        index += 1
        yield index, j, last


def arm_from_reason(why, guide):
    # Assign the arm only when explicitly indicated or the previous plan had just one active side.
    # Do not infer arm from success, later commands, or simulator-private object state.
    m = re.match(r'^(?:the )?(?:image-guided )?(left|right)(?:[- ](?:hand|arm|approach|gripper|jaw|transport|transfer|carry|bottle|lift))\b',
                 why.lower())
    if m and 'bottle' not in m[0]:
        return m[1], 'explicit'
    m = re.search(r'\b(left|right) (?:arm|gripper|jaw) (?:has stalled|stalled|did not advance|barely moved)', why.lower())
    if m:
        return m[1], 'explicit'
    act = [a for a in ('left','right') if guide[a]['entities']]
    return (act[0],'sole_active') if len(act)==1 else (None,'ambiguous')


def reference(before, root, k, prev, arm):
    keys = ['eef_x_px','eef_y_px','named_gap_px','other_gap_px','old_named_nearest_px',
            'old_other_nearest_px','reference_horizon','prior_named_active','prior_other_active']
    vals = dict.fromkeys(keys, '')
    if not arm:
        return vals
    i = int(arm=='right')
    other = ('left','right')[1-i]
    active = prev['active'][arm]['entities']
    vals['prior_named_active']=int(bool(active))
    vals['prior_other_active']=int(bool(prev['active'][other]['entities']))
    eef = [e for e in active if e['kind']=='EEF']
    if not eef:
        return vals
    target = np.array(eef[-1]['points'][-1])*[320,240]
    end = prev['end']
    with np.load(root/'episodes'/k/'trace.npz',allow_pickle=False) as z:
        pos = z['head_xy'][end]*[320,240]
    distance = np.linalg.norm(pos-target,axis=1)
    vals.update(eef_x_px=round(float(target[0]),2), eef_y_px=round(float(target[1]),2),
                named_gap_px=round(float(distance[i]),2), other_gap_px=round(float(distance[1-i]),2))
    # After-the-fact comparison only. Reproject onto the head image of each version.
    # The requested pixel in THIS run is held fixed. It might not be the old policy's own target.
    with np.load(before/'episodes'/k/'trace.npz',allow_pickle=False) as z:
        nxt = z['head_xy'][end+1:end+33]*[320,240]
    vals['reference_horizon']=len(nxt)
    if len(nxt):
        nearest = np.linalg.norm(nxt-target, axis=-1).min(0)
        vals.update(old_named_nearest_px=round(float(nearest[i]),2),old_other_nearest_px=round(float(nearest[1-i]),2))
    return vals


def one(root, before, e, arms, tags):
    k=e['case']
    info=read(root/'episodes'/k/'episode.json')
    assert int(e['success'])==int(info['success'])
    blocks=info['chunks']
    result=[]
    for index,j,last in switches(info):
        prev=blocks[j-1]
        b=blocks[j]
        final=blocks[last]
        start=b['start']+1
        assert start==j*32+1==prev['end']+1
        why=b['guide']['route_reason'].strip()
        tag=tags.get(why,'')
        arm,source=arm_from_reason(why,prev['active']) if tag=='S' else (None,'')
        sides=('left','right')
        tracking=[arms[k,j-1,s] for s in sides]
        direct=[arms[k,j,s] for s in sides]
        p=tracking[sides.index(arm)] if arm else None
        other=tracking[1-sides.index(arm)] if arm else None
        loc=TIMES[j-1] if j<=4 else TIMES[4 if start<=256 else 5]
        program=b['guide']['program']
        def moved(side):
            return any(q[side] is not None for q in program)
        def reopening(s):
            u,v=tracking[s],direct[s]
            return float(u['grip_start'])>=.6 and float(u['grip_end'])<=.3 and any(
                step[sides[s]] is not None and step[sides[s]]['open'] is not None and
                step[sides[s]]['open']>=.6 for step in program)
        mean_gap=max(float(d['final_error_mm']) for d in direct)
        r=dict(case=k,stage=e['stage'],task=e['task'],seed=info['seed'],entry=index,
               first_step=start,last_step=final['end'],first_chunk=j,
               last_chunk=last,direct_chunks=1+last-j,direct_steps=final['end']-b['start'],
               step_limit=info['step_limit'],time_bin=loc,elapsed_budget_pct=round(100*(start-1)/info['step_limit'],3),
               code=tag,category=CATEGORIES.get(tag,''),reason=why,
               previous_wam_subtask=prev['guide']['subtask'],direct_subtask=b['guide']['subtask'],
               directed_arm='+'.join(s for s in sides if moved(s)),
               first_waypoints=len(program),first_program_clipped=int(b['direct']['schedule'][-1]['end']>32 or
                                                                 len(b['direct']['schedule'])<len(program)),
               returned=int(last+1<len(blocks)),final_success_here=int(last==len(blocks)-1 and info['success']),
               old_success=int(e['old_success']),success=int(e['success']),outcome=e['outcome'],
               stall_arm=arm or '',arm_source=source,
               prior_requested_mm=p['requested_mm'] if p else '',
               prior_observed_mm=p['observed_mm'] if p else '',
               prior_other_observed_mm=other['observed_mm'] if p else '',
               prior_mean_error_mm=p['mean_error_mm'] if p else '',
               max_final_error_mm=mean_gap,
               immediate_reopen_requested=int(any(reopening(s) for s in (0,1))))
        for s,side in enumerate(sides):
            for attr in ('requested_mm','observed_mm','mean_error_mm','grip_start','grip_end'):
                r['previous_'+side+'_'+attr]=tracking[s][attr]
            for attr in ('requested_mm','observed_mm','final_error_mm','grip_end'):
                r['first_direct_'+side+'_'+attr]=direct[s][attr]
        r.update(reference(before,root,k,prev,arm))
        result.append(r)
    assert sum(t['direct_chunks'] for t in result)==int(e['direct_chunks'])
    return result


def extract(root, before, folder, labels, blind=False):
    eps=read_rows(folder/'switch_timing.csv')
    arms={(r['case'],int(r['chunk']),r['arm']):r for r in read_rows(folder/'arm_tracking.csv')}
    if blind:
        def phrases(e):
            info=read(root/'episodes'/e['case']/'episode.json')
            return [info['chunks'][j]['guide']['route_reason'].strip() for _,j,_ in switches(info)]
        with ThreadPoolExecutor(10) as pool:
            unique=sorted({s for ss in pool.map(phrases,eps) for s in ss})
        write_rows(folder/'unlabeled.csv',[dict(reason=s) for s in unique])
        return
    tags=codebook(labels)
    with ThreadPoolExecutor(10) as pool:
        rows=[q for group in pool.map(lambda e:one(root,before,e,arms,tags),eps) for q in group]
    assert {e['reason'] for e in rows}==tags.keys() and all(e['code'] in CATEGORIES for e in rows)
    write_rows(folder/'switch_events.csv',rows)
    print('verified',len(rows),'direct runs,',len(tags),'distinct stated reasons')


def counts(rows):
    c=Counter(e['outcome'] for e in rows)
    return dict(n=len(rows),both=c['both'],gained=c['gained'],lost=c['lost'],neither=c['neither'],
                success=c['gained']+c['both'],old_success=c['lost']+c['both'],net=c['gained']-c['lost'])


def percentage(x,y):
    return round(100*x/y,3) if y else None


def mid(rows,key):
    x=[float(e[key]) for e in rows if e[key]!='']
    return round(median(x),3) if x else None


def aggregate(rows, episodes):
    first=[e for e in rows if int(e['entry'])==1]
    again=[e for e in rows if int(e['entry'])>1]
    assert len({r['case'] for r in first})==len(first)==sum(int(e['direct_chunks'])>0 for e in episodes)
    report=dict(whole=counts(episodes),takeover=counts(first),
                never=counts([x for x in episodes if not int(x['direct_chunks'])]),
                n_entries=len(rows),reentries=len(again),episodes_reentering=len({e['case'] for e in again}),
                n_returns=sum(int(e['returned']) for e in rows),
                direct_blocks=sum(int(e['direct_chunks'])for e in rows),
                direct_steps=sum(int(e['direct_steps']) for e in rows),
                median_first_step=mid(first,'first_step'),median_first_budget_pct=mid(first,'elapsed_budget_pct'),
                median_direct_steps=mid(rows,'direct_steps'),
                categories={},timing={})
    for field in ['whole','takeover','never']:
        q=report[field]
        q.update(p_gain=percentage(q['gained'],q['n']-q['old_success']),
                 p_loss=percentage(q['lost'],q['old_success']),delta_pp=percentage(q['net'],q['n']))
    for group,tag,codes in [('categories','code',CATEGORIES),('timing','time_bin',TIMES)]:
        for code in codes:
            chosen=[e for e in first if e[tag]==code]
            total=[e for e in rows if e[tag]==code]
            report[group][code]=dict(**counts(chosen),reentries=len(total)-len(chosen),
                                     n_entries=len(total),episode_ends_successfully_in_run=sum(int(e['final_success_here']) for e in total))
    assert sum(e['n_entries'] for e in report['categories'].values())==len(rows)
    assert sum(e['net'] for e in report['categories'].values())==report['takeover']['net']
    assert sum(e['net'] for e in report['timing'].values())+report['never']['net']==report['whole']['net']
    assert report['n_entries']-report['n_returns']==sum(r['final_route']=='KEYPOSE' for r in episodes)
    # At each boundary, exclude earlier takeovers and previously terminated episodes.
    report['risk_by_step']={}
    for t in range(33,max(int(e['steps']) for e in episodes)+1,32):
        risk=[r for r in episodes if int(r['steps'])>=t and
              (not r['first_keypose_step'] or int(r['first_keypose_step'])>=t)]
        now=[e for e in risk if e['first_keypose_step']==str(t)]
        if risk:
            report['risk_by_step'][str(t)]=dict(at_risk=len(risk),first_direct=len(now),
                                              pct=percentage(len(now),len(risk)))
    assert sum(r['first_direct'] for r in report['risk_by_step'].values())==len(first)
    report['first_65']=counts([e for e in first if int(e['first_step'])<=65])
    report['first_97_plus']=counts([e for e in first if int(e['first_step'])>=97])
    s=[e for e in first if e['code']=='S']
    named=[e for e in s if e['arm_source']=='explicit']
    act=[e for e in named if int(e['prior_named_active'])==1]
    stall=dict(explicit=counts(named),active=counts(act),thresholds={})
    by_case={e['case']:e for e in episodes}
    for threshold in (10,20,30):
        quiet=[e for e in act if float(e['prior_observed_mm'])<threshold]
        low_both=[e for e in quiet if float(e['prior_requested_mm'])<threshold]
        diff=[e for e in low_both if float(e['prior_other_observed_mm'])>=50]
        matched=[e for e in diff if float(by_case[e['case']]['max_jaw_gap_mm'])<=20 and
                 by_case[e['case']]['timing']=='old_unfinished']
        stall['thresholds'][str(threshold)]=dict(quiet=counts(quiet),low_request=counts(low_both),
            other_moved=counts(diff),near_prefix=counts(matched),median_named_mm=mid(diff,'prior_observed_mm'),
            median_command_mm=mid(diff,'prior_requested_mm'),median_other_mm=mid(diff,'prior_other_observed_mm'),
            median_other_pixel_gap=mid(diff,'other_gap_px'),pixel_gap_n=sum(bool(e['other_gap_px']) for e in diff))
    report['stall']=stall
    report['open_after_close']=counts([e for e in first if int(e['immediate_reopen_requested'])])
    return report


def paired_change(clean, random):
    # Symmetric decomposition of empirical proportions, not a causal model.
    def unpack(d):
        n=d['n']
        b=d['old_success']/n
        g=d['gained']/(n-d['old_success'])
        l=d['lost']/d['old_success']
        return b,g,l
    bc,gc,lc=unpack(clean)
    br,gr,lr=unpack(random)
    x=(bc-br)*((gc+gr+lc+lr)/2)
    y=(1-(bc+br)/2)*(gr-gc)
    z=-(bc+br)/2*(lr-lc)
    d=random['net']/random['n']-clean['net']/clean['n']
    assert abs(d-(x+y+z))<1.e-12
    return dict(delta_gap_pp=round(d*100,4),baseline_mix_pp=round(x*100,4),
                change_in_gain_rates_pp=round(y*100,4),change_in_loss_rates_pp=round(z*100,4))


def validate(folder, create=False, terminal=True):
    rows=read_rows(folder/'switch_events.csv')
    episodes=read_rows(folder/'switch_timing.csv')
    if terminal:
        assert len(episodes)==500
        assert all(sum(e['stage']==mode for e in episodes)==250 for mode in ('c2c','c2r'))
    prev={e['case']:e for e in episodes}
    assert len(prev)==len(episodes)
    for r in rows:
        rec=prev[r['case']]
        assert all(rec[k]==r[k] for k in ['stage','task','old_success','success','outcome'])
        assert CATEGORIES[r['code']]==r['category']
        assert int(r['first_step'])==int(r['first_chunk'])*32+1
        assert int(r['last_step'])-int(r['first_step'])+1==int(r['direct_steps'])
        assert int(r['direct_chunks'])==1+int(r['last_chunk'])-int(r['first_chunk'])
        if r['entry']=='1':
            assert r['first_step']==rec['first_keypose_step']
            assert r['reason']==rec['first_direct_reason'].strip()
        if r['arm_source']=='explicit':
            assert r['stall_arm'] in ('left','right') and r['code']=='S'
    if terminal:
        decisions=read_rows(folder/'decisions.csv')
        db={(e['case'],int(e['chunk'])):e for e in decisions}
        visited=set()
        for r in rows:
            k=r['case']
            a,b=int(r['first_chunk']),int(r['last_chunk'])
            assert db[k,a-1]['route']=='WAM' and db[k,a]['route_reason'].strip()==r['reason']
            assert db[k,b]['last_step']==r['last_step']
            for i in range(a,b+1):
                assert db[k,i]['route']=='KEYPOSE' and (k,i) not in visited
                visited.add((k,i))
            assert int(r['returned'])==int((k,b+1) in db)
            if (k,b+1) in db:
                assert db[k,b+1]['route']=='WAM'
        assert visited=={k for k,v in db.items() if v['route']=='KEYPOSE'}
    o={}
    for mode in ['c2c','c2r']:
        a=aggregate([e for e in rows if e['stage']==mode],[e for e in episodes if e['stage']==mode])
        if terminal:
            u=read(folder/'summary.json')['per_mode'][mode]
            assert a['n_entries']==u['handovers'] and a['n_returns']==u['returns']
            assert a['direct_steps']==u['direct_steps'] and a['direct_blocks']==u['direct_chunks']
            for k in ['both','neither','lost','gained']:
                assert u[k]==a['whole'][k]
        o[mode]=a
        print(mode,a['n_entries'],'entries /',a['takeover']['n'],'episodes /',a['reentries'],'re-entries')
    o['difference']=paired_change(o['c2c']['whole'],o['c2r']['whole'])
    o['reason_labels']=CATEGORIES
    path=folder/'switch_reasons.json'
    if create:
        path.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    assert o==read(path)
    print('All direct blocks accounted for. Matched-score difference',o['difference'])
    return o


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path)
    cli.add_argument('--previous',type=Path)
    cli.add_argument('--labels',type=Path,help='Reviewed dictionary or an earlier switch_events.csv')
    cli.add_argument('--blind',action='store_true',help='Output distinct stated reasons alone for review.')
    cli.add_argument('--folder',type=Path,required=True)
    args=cli.parse_args()
    if args.blind or args.labels:
        assert args.root and args.previous
        extract(args.root, args.previous, args.folder, args.labels, blind=args.blind)
    if not args.blind:
        validate(args.folder,create=bool(args.labels))
