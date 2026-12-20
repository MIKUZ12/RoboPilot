"""Formal episode-level aggregates. No online updates or cross-split pairing by seed."""
from summary37 import *
def split(rows0,name):
    return [o for o in rows0 if o['stage']==name]
def stats(summary,episodes,decisions):
    D=summary['tasks']
    def ratio(es):return dict(n=len(es),passed=sum(int(e['success'])for e in es))
    def analysis(mode):
        group=split(episodes,mode)
        a={e['case']:e for e in group}
        blocks=[b for b in decisions if b['case']in a]
        bset={b['case'] for b in blocks if b['mode']=='repair'}
        cited={b['case'] for b in blocks if b['lesson']!='none'}
        applied={b['case'] for b in blocks if b['use']=='apply'}
        fixed={b['case'] for b in blocks if b.get('guard')=='fixed'}
        top=collections.Counter(b['fault']for b in blocks if b['fault']!='none')
        reasons=collections.Counter(e['reason']for e in group)
        ev={k:sum(int(e[k]) for e in group)for k in ['calls','chunks','usage_received',*USAGE]}
        assert ev['usage_received']<=ev['chunks'] and ev['cached_input_tokens']<=ev['prompt_tokens']
        ev['uncached_input']=ev['prompt_tokens']-ev['cached_input_tokens']
        return dict(execution=ratio(group),touches=ratio([a[k]for k in bset]),untouched=ratio([x for i,x in a.items()if i not in bset]),
                    cites=ratio([a[k]for k in cited]),applies=ratio([a[k]for k in applied]),fixed=ratio([a[k]for k in fixed]),
                    repairs=sum(b['mode']=='repair' for b in blocks),tactics=dict(collections.Counter(b['tactic']for b in blocks if b['mode']=='repair')),
                    fault_tags=dict(top.most_common()),reasons=dict(reasons),tokens=ev,
                    max_time_s=max(float(e['seconds']) for e in group),avg_time_s=statistics.mean(float(e['seconds']) for e in group))
    if len(D)!=50:return {m:analysis(m) for m in M['configs'] if split(episodes,m)}
    v=[D[t]['difference_pp'] for t in tasks];x=np.asarray(v)
    rng=np.random.default_rng(42950)
    resampled=rng.choice(x,size=(20000,50),replace=True).mean(axis=-1)
    assert abs(x.mean()-summary['difference_pp'])<1e-6
    layers=dict(decreased=[t for t in tasks if D[t]['difference_pp']<0],increased=[t for t in tasks if D[t]['difference_pp']>0],
               unchanged=[t for t in tasks if D[t]['difference_pp']==0],perfect=[t for t in tasks if D[t]['c2c']['passed']==5 and D[t]['c2r']['passed']==5],
               floors=[t for t in tasks if D[t]['c2c']['passed']==0 and D[t]['c2r']['passed']==0],
               paired_task_resampling_95=np.quantile(resampled,[.025,.975]).round(2).tolist(),
               resampling_seed=42950,resampling_replicates=20000)
    return {m:analysis(m)for m in M['configs']}|{'task_groups':layers}
if __name__=='__main__':
    results=stats(read(A/'summary.json'),rows(A/'episodes.csv'),rows(A/'decisions.csv'))
    write(A/'contrast.json',results)
    print('certified',results['c2c']['execution'],results['c2r']['execution'])
