"""Incremental, evidence-linked motion lessons. No model imports or environment access."""
import json,re,hashlib
def canonical(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def fields(**keys):return dict(type='object',properties=keys,required=list(keys),additionalProperties=False)
def enum(*words):return dict(type='string',enum=list(words))
def sentence(n):return dict(type='string',minLength=1,description=f'Concise text, aim for {n} characters or less.')
def items(v,n,m):return dict(type='array',items=v,minItems=n,maxItems=m)

PROBLEMS=('none','occluded','small_command','tracking_gap','miss','wrong_object','slip','disturbance','wrong_order','stall','orientation','uncertain')
def check_form(card):
    return fields(effect=enum('initial','moving','confirmed','miss','uncertain'),fault=enum(*PROBLEMS),
        condition=sentence(108),mode=enum('start','continue','transition','inspect','repair','alternative'),
        expect=sentence(108),lesson=enum('none',*[el['id']for el in card['lessons']]))
def review_form(n,prev):
    idx=dict(type='integer',minimum=0,maximum=n-1)
    support=enum('observed','hypothesis','uncertain')
    skill=fields(block=idx,trigger=sentence(112),change=sentence(165),check=sentence(96),avoid=sentence(98),support=support)
    return fields(score_gap=sentence(200),score_gap_zh=sentence(168),evidence=items(idx,1,3),
        conditions=sentence(195),protect=sentence(116),alternative=sentence(148),wam=skill,recovery=skill,
        switch=fields(block=idx,when=sentence(128),first_pose=sentence(135),return_to_wam=sentence(106),support=support),
        past=fields(rule=enum('none',*[el['id']for el in prev['lessons']]),assessment=enum('confirmed','contradicted','unknown','unused'),
                    block=idx,reason=sentence(104)),meaning_zh=sentence(152),wam_zh=sentence(168),
        recovery_zh=sentence(160),switch_zh=sentence(152),demonstration=sentence(118))
def validate(x,rule):
    if rule['type']=='object':
        assert type(x) is dict and set(x)==set(rule['required'])
        for k,v in x.items():validate(v,rule['properties'][k])
    elif rule['type']=='array':
        assert type(x) is list and rule['minItems']<=len(x)<=rule['maxItems']
        for v in x:validate(v,rule['items'])
    elif rule['type']=='integer':
        assert type(x) is int and rule['minimum']<=x<=rule['maximum']
    else:
        assert type(x) is str and 0<len(x.strip())<=960 and not re.search(r'https?://|~~~|<script|<system>|sk-[A-Za-z0-9_-]{18,}',x,re.I)
        assert not rule.get('enum') or x in rule['enum']
