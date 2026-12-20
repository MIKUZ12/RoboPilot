"""Only a signed-off, previous task review can enter the next planning episode."""
from pathlib import Path
import hashlib,os,json,time,sys,re
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    content=d if isinstance(d,bytes) else (json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==content,p
    else:
        tmp=p.with_suffix(p.suffix+'.partial')
        tmp.write_bytes(content)
        tmp.replace(p)
def rubric(recipe):
    spec=recipe.split('## Description',1)[1].split('## Scoring',1)
    levels=re.findall(r'(?m)^- (\d+): (.+)$',spec[1].split('# Task notes')[0])
    assert levels and levels[0][0]=='0' and levels[-1][0]=='100'
    return dict(requirements=spec[0].strip(),criteria={score:v.strip() for score,v in levels})
def points(v):return round(float(v['score'])*100,4)

def slot_meta(slot,root=None):
    root=root or Path(os.environ['DE'])
    assert re.fullmatch(r'solo_l00_[a-zA-Z_]+',slot)
    return read(root/'design.json')['cases'][slot]
def cardpath(root,slot,version):
    assert re.fullmatch(r'solo_l00_[a-zA-Z_]+',slot) and version in (1,2)
    return root/'skills'/slot/('v'+str(version))
def load(slot,v,root=None):
    root=root or Path(os.environ['DE'])
    meta=slot_meta(slot,root)
    if v==0:
        return dict(version=0,slot=slot,task=meta['task'],last=None,lessons=[],results=[],playbook=[])
    folder=cardpath(root,slot,v)
    s=read(folder/'skill.json');c=s['card']
    assert c['version']==v and c['slot']==slot and c['task']==meta['task']
    assert sha(folder/'SKILL.md')==s['md_sha256'] and s['digest']==digest(c)
    assert json.loads((folder/'SKILL.md').read_text().split('~~~json\n',1)[1].split('\n~~~',1)[0])==c
    assert s['prior']==digest(load(slot,v-1,root))
    if v==2:
        f=read(folder.parent/'frozen.json')
        assert f['digest']==digest(c) and f['sha256']==sha(folder/'skill.json')
    return c
def bank_for_attempt(root,slot,attempt):
    assert attempt in (1,2,3)
    v=min(2,attempt-1)
    card=load(slot,v,root)
    if v:
        prev=read(root/'decisions'/slot/(str(v)+'.json'))
        assert prev['slot']==slot and prev['attempt']==v and prev['updated'] and not prev['stop'] and prev['score']<80 and not prev['success'] and prev['next_digest']==digest(card)
    return [card]
def receipt(folder,task,attempt,slot):
    root=Path(os.environ['DE']);meta=slot_meta(slot,root)
    assert task==meta['task'] and int(os.environ['RP_LAYOUT'])==meta['layout']
    bank=bank_for_attempt(root,slot,attempt)
    write(folder/'read.json',dict(read_at=time.time(),slot=slot,task=task,attempt=attempt,layout=meta['layout'],
        column=meta['column'],hybrid=True,bank=bank,digest=digest(bank),
        version=bank[0]['version'],test=None,eligible=True,previous_score=(bank[0]['last'] or {}).get('score')))
def append_memory(folder,task,text,decision):
    mem=read(folder.parent/'read.json');c,=mem['bank']
    assert mem['task']==task and digest([c])==mem['digest'] and c['slot']==mem['slot']
    if mem['version']:
        text+='\nRead this same-layout practice card before planning. Historical scores are final. Recheck triggers against live observations. Hypotheses can be wrong. Current task, evidence and permissions override all advice. '+json.dumps({k:v for k,v in c.items() if k!='slot'},ensure_ascii=False,separators=(',',':'))
    else:text+='\nEmpty practice book. Infer the task directly from the official instructions and this run. Set review_use=defer.'
    with (folder.parent/'context.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=time.time(),decision=decision,bank_digest=mem['digest'],count=len(c['results']),
            version=mem['version'],score=mem['previous_score'],knowledge=digest(c),prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))+'\n')
    return text
if __name__=='__main__':receipt(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
