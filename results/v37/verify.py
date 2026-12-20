"""Recompute published statistics from the historical scorecards, with no GPU."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, math, statistics

ROOT=Path(__file__).resolve().parent
def table(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def passed(v):
    if v in ('1','1.0','True','true'):return True
    if v in ('0','0.0','False','false'):return False
    raise ValueError(v)
def score(name, data, key, k, n, grade=None):
    assert len(data)==n and sum(passed(x[key]) for x in data)==k, name
    avg='  points %.3f'%statistics.mean(float(x[grade]) for x in data) if grade else ''
    print(f'{name:<40s} {k:>3}/{n:<3} {k/n:6.1%}'+avg)
def check():
    manifest=json.loads((ROOT/'archive_manifest.json').read_text())
    for f,r in manifest.items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==r['sha256'],f
        assert len(table(f))==r['rows'],f
    print(f'Checked {len(manifest)} historical tables')
    score('RoboTwin initial Clean',table('robotwin/clean_initial/episodes.csv'),'success',201,250)
    for k,n in [('prior_success',201),('solo_success',193),('terra_success',203)]:
        score('RoboTwin Clean 6ep / '+k,table('robotwin/clean_6ep/paired_episodes.csv'),k,n,250)
    score('RoboTwin SOL',table('robotwin/sol/by_scene.csv'),'sol_success',197,250)
    s=table('robotwin/clean_10ep/scenes.csv')
    for i,n in enumerate([46,45,46],1):
        score('RoboTwin Clean 10ep / round '+str(i),[r for r in s if r['round']==str(i)],'score',n,50)
    r=table('robotwin/frozen/episodes.csv')
    assert len(r)==len({row['case'] for row in r})==603
    score('RoboTwin frozen / practice',[x for x in r if x['stage']=='practice'],'success',88,103)
    for stage,n in [('c2c',225),('c2r',94)]:
        a=[x for x in r if x['stage']==stage]
        assert set(Counter(x['task'] for x in a).values())=={5}
        score('RoboTwin frozen / '+stage,a,'success',n,250)
    a=table('robodojo/four_way/episodes.csv')
    for mode,col,n in [('wam','solo',13),('wam','read',16),('hybrid','solo',17),('hybrid','read',11)]:
        s=[x for x in a if x['phase']==mode and x['column']==col]
        assert len(set((x['task'],x['layout']) for x in s))==40
        score('RoboDojo four-way / '+mode+' / '+col,s,'success',n,40,'score')
    b=table('robodojo/wam_42/episodes.csv')
    for mode,n in [('p1',8),('p2',6),('wam',5)]:
        score('RoboDojo WAM / '+mode,[x for x in b if x['phase']==mode],'success',n,42,'score')
    c=table('robodojo/hybrid_42/episodes.csv')
    assert len(c)==104
    def stop(rows):
        selected=[]
        for task in sorted({x['task'] for x in rows}):
            attempts=sorted([r for r in rows if r['task']==task],key=lambda r:int(r['attempt']))
            for x in attempts:
                if passed(x['success']) or float(x['score'])>=80 or x['attempt']=='3':
                    selected.append(x)
                    break
            assert selected[-1]['task']==task
        return selected
    score('RoboDojo WAM / retrospective',stop(b),'success',11,42,'score')
    score('RoboDojo hybrid / first',[x for x in c if x['attempt']=='1'],'success',9,42,'score')
    chosen=stop(c)
    assert all(passed(x['selected'])==(x in chosen) for x in c)
    score('RoboDojo hybrid / conditional',chosen,'success',13,42,'score')
    assert all(x['status']!='PLANNER_ERROR' for x in chosen)
if __name__=='__main__':check()
