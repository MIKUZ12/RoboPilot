"""Three versioned RoboTwin cards. Only completed public trajectories enter the independent reviewer."""
from rt37_jitter_eval.common import read,write,sha
from rt37_jitter_eval.planner import Planner,MODEL,build_task_recipe,obj,enum,array
from pathlib import Path
import time,re,os,json,hashlib,base64
from rt37_jitter_eval import lessons as ln
HOME=Path(os.environ["ZR"])
def canonical(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False,sort_keys=True)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def data(path,bin):
    if path.exists():assert path.read_bytes()==bin
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        p=path.with_suffix(path.suffix+'.writing');p.write_bytes(bin);p.replace(path)
def record(path,x):
    if path.exists():assert read(path)==x,path
    else:write(path,x)
def official(task,instruction):
    src=read(HOME/'protocol/rules.json')[task]
    return src
def rule(t):
    src=read(HOME/'protocol/rules.json')[t]
    return dict(task=t,scoring='RoboTwin env.eval_success is binary. 1 means the native check passed. 0 means it did not pass within this attempt. No partial credit is assigned.',
                checker_sha256=hashlib.sha256(src.encode()).hexdigest())
def bank(t,n,test=False):
    return HOME/'skills'/t/f'v{n}'
def read_skill(task,n,test=False):
    if n==0:
        assert not test
        return dict(task=task,version=0,rule=rule(task),last=None,interaction=None)
    p=bank(task,n,test)
    x=read(p/'skill.json')
    assert x['card']['version']==n and x['task']==x['card']['task']==task
    md=p/'SKILL.md'
    assert sha(md)==x['markdown_sha256'] and digest(x['card'])==x['digest']
    actual=json.loads(md.read_text().split('~~~json\n')[1].split('\n~~~')[0])
    assert actual==x['card'] and actual['rule']==rule(task)
    if test:
        assert n==read(HOME/'protocol/budget.json')['practice_by_task'][task]
        pinned=read(HOME/'skills'/task/'freeze.json')
        assert sha(p/'skill.json')==pinned['file_sha256'] and digest(actual)==pinned['digest']
    return actual
PROMPT=ln.REVIEW+"""
RoboTwin demo_clean. env.eval_success gives 1 for complete success, 0 otherwise. Never invent partial scores. The static check_success and current instruction are supplied. Keep hidden variables symbolic and convert them into tentative visible checks. Never invent a side or order. Public views are head-camera only. The reviewer may see short current-check labels from planning; these are prior claims, not authoritative evidence. Idle plus still means excursions under 2 mm. The frozen WAM receives separate EEF/OBJECT motion guidance and an optional moving-object mask. Its only interaction controls are issue, keep or idle with ordered normalized paths. Do not propose a new gripper or camera command. Match the next cue and the check to the current task. Keep all English instructions short. Leave scene-specific names, mappings, sides and colours in last-episode evidence unless fixed by the task itself. In reusable rules use the current designated holder or target and its instructed destination. A different object is not a violation when the task permits either order. A previous planner binding can be wrong. For EEF paths, approach.gap_px gives initial, nearest, terminal pixel distance of the jaw to the active endpoint, jaw_minus_end_px is the signed closest residual (+right,+down). A gap is not itself an error or proof of contact."""
class Reviewer(Planner):
    def _developer_instructions(self,*args,**kw):return PROMPT
def infer(req,pic,ctx):
    log=req['episode']
    previous=req['previous'].get('lessons',[])
    SCHEMA=ln.review_form(previous,len(log['blocks']))
    query=[dict(type='text',text=canonical(req)),dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(pic).decode(),detail='high'),camera_name='summary',decision=req['version'])]
    at=time.monotonic()
    for i in range(5):
        cli=None
        try:
            cli=Reviewer(ctx/str(time.time_ns()))
            cli.start_episode(req['version'],log['task'],log['instruction'],'')
            out=cli.decide(query,SCHEMA)
            assert out['model']==MODEL
            ad=json.loads(out['choices'][0]['message']['content'])
            ln.validate_advice(ad,previous,log['blocks'])
            return ad,dict(model=MODEL,effort='medium',elapsed=time.monotonic()-at,calls=i+1,reviewed_at=time.time(),input_digest=digest(req),prompt_sha=digest(PROMPT))
        except Exception as ex:
            print('Review response',log['task'],i,type(ex).__name__,flush=True)
            if i==4:raise
            time.sleep(3*2**i)
        finally:
            if cli:cli.close()
def render(card,ad,checker,traces):
    last=card['last'];t=card['task']
    lines=['---','name: robotwin-'+t.replace('_','-'),'description: "Read before planning '+t+' with RoboPilot V3.7 and Terra."','---','',
      '# '+ad['title_zh'],'',t+' · 第 '+str(card['version'])+' 次复盘 · 原生得分 '+str(last['score'])+' / 1 · 已执行 '+str(last['steps'])+' / '+str(last['limit'])+' 步','',
      '## 1. 任务成功标准与上一局得分','',ad['goal_zh'],'','原生检查通过记 1，否则记 0。RoboTwin 不给部分分。','','**根据上一局画面和动作做出的解释**　'+ad['gap_zh'],'',ad['evidence_zh'],'',
      '## 2. 如何给 WAM 下指令','',ad['guidance_zh'],'','按当前场景选择目标和手臂。先观察上一条引导是否生效，再判断是否保留。','','### 技能存档（checklist 仅供复核）','','~~~json',json.dumps(card,ensure_ascii=False,indent=2),'~~~','',
      '### 原生成功判定源码','','~~~python',checker,'~~~','']
    i=lines.index('### 技能存档（checklist 仅供复核）')
    lines[i:i]=ln.lesson_md(card,ad,traces)
    return '\n'.join(lines).encode()
def review(case,feedback,previous,label,checkpoint):
    log=feedback['proof']['evidence']; t=feedback['task']; n=previous["version"]+1; p=bank(t,n)
    assert n in (1,2,3) and log['task']==t and previous==read_skill(t,n-1)
    assert log['outcome']==feedback['status'] and log['outcome'] in ('SUCCESS','TIMEOUT','PLANNER_ERROR')
    assert feedback['success']==(log['outcome']=='SUCCESS') and log['executed']==feedback['steps']>0
    assert len(log['blocks'])==feedback['n_chunks'] and log['executed']<=log['limit']
    assert case.startswith('practice/'+t+'/') and not (HOME/'skills'/t/'freeze.json').exists()
    proof=feedback['proof'];raw=base64.b64decode(proof['image'],validate=True)
    assert hashlib.sha256(raw).hexdigest()==proof['image_sha256']
    stamp={k:v for k,v in proof.items() if k.endswith('_sha256')}
    req=dict(version=n,score=int(feedback['success']),episode=log,previous=previous,criterion=rule(t),task_recipe=official(t,log['instruction']))
    if (p/'skill.json').exists():
        existing=read(p/'skill.json')
        assert existing['case']==case and existing['hashes']==stamp and existing['review']['input_digest']==digest(req)
        return read_skill(t,n)
    data(p/'observations.jpg',raw);record(p/'input.json',req)
    ad,meta=infer(req,raw,Path(os.environ['ZH'])/'private/reviewer'/label/case)
    lessons,traces=ln.merge(t,n,previous,ad,log['blocks'])
    card=dict(task=t,version=n,rule=rule(t),lessons=lessons,checklist=ad['checklist'],
              last=dict(score=req['score'],termination=log['outcome'],steps=log['executed'],limit=log['limit'],why=ad['why']),
              interaction=dict(protect=ad['protect'],before_transition=ad['handoff']))
    data(p/'SKILL.md',render(card,ad,read(HOME/'protocol/rules.json')[t],traces))
    record(p/'skill.json',dict(task=t,case=case,checkpoint=checkpoint,card=card,advice=ad,evidence=traces,digest=digest(card),hashes=stamp,prior=digest(previous),
                               markdown_sha256=sha(p/'SKILL.md'),review=meta))
    assert card==read_skill(t,n)
    return card
