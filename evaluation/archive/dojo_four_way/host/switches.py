"""Episode and contiguous direct-control spans. Post-hoc native counters stay completely outside planner and reviewer."""
from audit37 import *
def pairs(rows):
    lookup={(r['task'],r['layout'],r['column'],r['phase']):r for r in rows}
    table=[]
    for z in rows:
        if z['phase']!='hybrid':continue
        t,l,c=z['task'],z['layout'],z['column']
        w=lookup[t,l,c,'wam']
        table.append(dict(task=t,layout=l,column=c,slot=z['slot'],handoff=z['direct']>0,direct=z['direct'],returns=z['returns'],
                wam_score=w['score'],hybrid_score=z['score'],wam_ok=w['success'],hybrid_ok=z['success'],
                score_change=z['score']-w['score'],success_change=int(z['success'])-int(w['success'])))
    assert len(table)==80
    return table
def span_report(folder,case):
    task=case['task'];slot=case['slot']
    raw=read(folder/'blocks.json')
    seq=read(folder/'evidence.json')['blocks']
    trace=(read(folder/'score_trace.json')['events'] if (folder/'score_trace.json').exists() else [])
    assert len(raw)==len(seq)
    x=np.load(folder/'public.npz',allow_pickle=False)
    obs=xyz(x['tcp'].reshape(-1,2,10))
    cmd=xyz(x['cmd_tcp'].reshape(-1,2,10))
    out=[];start=0
    while start<len(raw):
        if seq[start]['route']!='KEYPOSE':
            start+=1;continue
        i=start
        while i<len(raw)and seq[i]['route']=='KEYPOSE':i+=1
        assert start>0 and seq[start-1]['route']=='WAM'
        b=raw[start];e=b['execution'];u,v=seq[start]['span'][0],seq[i-1]['span'][1]
        act=obs[u:min(len(obs),v+1)]
        tar=cmd[u:u+len(act)-1]
        used=[j for j,a in enumerate(('left','right'))if any(s[a] for y in raw[start:i] for s in y['execution']['program'])]
        assert used
        mm=lambda x:np.linalg.norm(x,axis=-1)*1000
        excursion=float(mm(act[:,used]-act[0,used]).max())
        error=float(mm(tar[:,used]-act[1:,used]).mean())if len(tar)else None
        before=[r for r in trace if r['control']<=u]
        after=[r for r in trace if u<r['control']<=v]
        def numbers(a):
            if not a:return dict(credit=None,violation=None)
            return dict(credit=int(a[-1]['credited']),violation=list(a[-1]['violations']))
        prev=numbers(before);last=numbers(before+after)
        changed=bool(before and after and last['credit']>prev['credit'])
        out.append(dict(task=task,layout=case['layout'],column=case['column'],phase=case['phase'],slot=slot,success=case['success'],
               score=case['score'],begin_block=start,end_block=i-1,first=u,end_exclusive=v,blocks=i-start,handback=i<len(seq),
               reason=e['reason'],trigger=e['check']['fault'],effect=e['check']['effect'],mode=e['check']['mode'],
               entry_from=seq[start-1]['subtask'],check=e['check']['expect'],after_feedback=seq[i]['cue']if i<len(seq)else None,
               next_effect=seq[i]['interpretation']['effect']if i<len(seq)else None,
               program=sum(len(y['execution']['program'])for y in raw[start:i]),
               capped=sum(int(y['execution']['schedule']['truncated'])for y in raw[start:i]),
               active_arms='+'.join(['left','right'][j]for j in used),peak_motion_mm=round(excursion,2),
               tracked_mean_mm=round(error,2)if error is not None else None,
               raw_credit_before=prev['credit'],raw_credit_end=last['credit'],credit_rose=changed if before else None,
               violations_before=prev['violation'],violations_after=last['violation']))
        start=i
    assert sum(x['blocks']for x in out)==case['direct']
    return out
def build(root,path):
    rows=read(path/'episodes.json')
    matched=pairs(rows)
    spans=[s for z in rows if z['direct']for s in span_report(item(root,z['slot'],z['attempt']),z)]
    desc={}
    for c in ['solo','read']:
        group=[p for p in matched if p['column']==c]
        direct=[p for p in group if p['handoff']]
        events=[s for s in spans if s['phase']=='hybrid' and s['column']==c]
        sub=lambda a:dict(n=len(a),win=sum(p['success_change']>0 for p in a),loss=sum(p['success_change']<0 for p in a),fixed=sum(p['success_change']==0 for p in a),
            improved=sum(p['score_change']>0 for p in a),worse=sum(p['score_change']<0 for p in a))
        median=lambda key:round(float(np.median([z[key]for z in events if z[key]is not None])),2) if any(z[key] is not None for z in events)else None
        desc[c]=dict(used=sub(direct),unused=sub([p for p in group if not p['handoff']]),
            spans=len(events),handed_back=sum(z['handback']for z in events),
            credited=sum(bool(z['credit_rose'])for z in events),available=sum(z['credit_rose']is not None for z in events),
            peak=median('peak_motion_mm'),error=median('tracked_mean_mm'),blocks=median('blocks'),
            faults=dict(collections.Counter(z['trigger']for z in events)))
    csvout(path/'paired_control.csv',matched)
    if spans:csvout(path/'direct_intervals.csv',spans)
    write(path/'switches.json',dict(summary=desc,pairs=matched,spans=spans))
    print('intervals',len(spans),desc)
if __name__=='__main__':build(DE,DE/'audit')
