"""Canonical reporting denominator. A completed table requires 5 C2C and 5 C2R, plus 1–3 separate practice runs per task."""
from verify_eval import *
import io
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def metric(group):
    n=len(group)
    if not group:return {'n':0,'passed':0,'rate':None}
    passed=sum(int(o['success'])for o in group)
    stops=collections.Counter(o['reason']for o in group)
    assert n==sum(stops.values()) and passed==stops['SUCCESS']
    return dict(n=n,passed=passed,rate=passed*100/n,timeout=stops['TIMEOUT'],planner_error=stops['PLANNER_ERROR'],steps=sum(int(o['steps']) for o in group),
        blocks=sum(int(o['chunks']) for o in group),median_steps=statistics.median(int(o['steps'])for o in group),median_seconds=statistics.median(float(o['seconds'])for o in group),
        uses=sum(int(o['skill_refs'])>0 for o in group),repairs=sum(int(o['repairs'])>0 for o in group),retries=sum(int(o['retries'])for o in group),
        flagged_wrist=sum(int(o['wrist_flags'])>0 for o in group),calls=sum(int(o['calls'])for o in group),
        peak_wam_gib=max(float(o['peak_wam_gib']) for o in group),**{k:sum(int(o[k])for o in group)for k in ('usage_received',*USAGE)})
def total(episodes,candidates):
    out={s:metric([e for e in episodes if e['stage']==s])for s in M['configs']}
    out['practice_rounds']=[metric([x for x in episodes if x['stage']=='practice'and int(x['skill_version'])==i])for i in range(3)]
    out['difference_pp']=out['c2r']['rate']-out['c2c']['rate'] if all(out[k]['n'] for k in ('c2r','c2c')) else None
    out['filter']={s:dict(considered=sum(r['stage']==s for r in candidates),admitted=out[s]['n'],rejected=dict(collections.Counter(r['reason'] for r in candidates if r['stage']==s and not int(r['eligible']))))for s in M['configs']}
    return out
def task_view(t):
    f=A/t
    for k,h in read(f/'validated.json')['files'].items():assert sha(f/k)==h
    episodes=rows(f/'episodes.csv');candidates=rows(f/'candidates.csv')
    assert len(episodes)==10+CAP[t] and all(r['task']==t for r in episodes)
    return total(episodes,candidates)
def combine(fsheet):
    target=A/(fsheet+'.csv');tmp=target.with_suffix('.new')
    first=True
    with tmp.open('wb')as out:
        for t in tasks:
            with (A/t/(fsheet+'.csv')).open('rb')as h:
                if not first:h.readline()
                for b in iter(lambda:h.read(2<<20),b''):out.write(b)
            first=False
    tmp.replace(target)
def finalize():
    d={t:task_view(t) for t in tasks}
    for k in ['episodes','candidates','decisions']:combine(k)
    rows0=rows(A/'episodes.csv');elig=rows(A/'candidates.csv')
    assert len(rows0)==603 and {r['case'] for r in rows0}=={r['case']for r in elig if int(r['eligible'])}
    assert len({r['case'] for r in elig})==len(elig)
    s=total(rows0,elig)
    assert all(s[k]['n']==sum(count_for(k,t)for t in tasks) for k in M['per_task'])
    known=set();counts=collections.Counter()
    with (A/'decisions.csv').open(encoding='utf-8-sig',newline='') as f:
        for q in csv.DictReader(f):
            key=q['case'];thread=q['thread_digest']
            known.add((key,thread));counts[key]+=1
    assert len(known)==len({t for _,t in known})
    assert all(counts[o['case']]==int(o['chunks']) for o in rows0)
    for mode in M['configs']:
        assert all(d[t][mode]['n']==count_for(mode,t) for t in tasks)
    s['tasks']=d
    s['macro_mean']=(s['c2c']['rate']+s['c2r']['rate'])/2
    s['weights']=M['checkpoint'];s['protocol_sha']=sha(X/'protocol/protocol.json')
    s['frozen']={t:read(X/'skills'/t/'freeze.json')['digest'] for t in tasks}
    assert len(set(s['frozen'].values()))==50
    s['degradation_count']=sum(v['difference_pp']<0 for v in d.values())
    s['no_formal_feedback']=True;s['last_skill_version']=CAP;s['budget']=budget()
    cert=[]
    for t in tasks:
        a=dict(task=t,practice_n=CAP[t],practice_passed=d[t]['practice']['passed'],frozen_version=CAP[t])
        for k in ('c2c','c2r'):
            a.update({k+'_'+n:d[t][k][n]for n in ('n','passed','timeout','planner_error','steps','blocks','uses','repairs')})
        a['c2r_minus_c2c_pp']=d[t]['difference_pp'];a['frozen_skill_sha256']=s['frozen'][t]
        cert.append(a)
    csvwrite(A/'tasks.csv',cert)
    s['manifests']={n+'.csv':sha(A/(n+'.csv'))for n in ('tasks','episodes','decisions','candidates')}
    write(A/'summary.json',s)
    print('formal results',s['c2c']['passed'],s['c2r']['passed'],'out of',s['c2c']['n'],flush=True)
if __name__=='__main__':finalize()
