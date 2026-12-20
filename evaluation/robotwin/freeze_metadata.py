from pathlib import Path
import json,os,subprocess,sys,hashlib,tempfile
H=Path(os.environ['ZH'])
q=H/'private'
source=json.loads((Path.home()/'.codex/models_cache.json').read_text())
version=subprocess.check_output(['codex','--version'],text=True).strip().split()[-1]
assert version==source['client_version']
catalog=q/'metadata.json'
models=source['models'];target=[m for m in models if m.get('slug')=='gpt-6.1-terra']
assert len(target)==1
with tempfile.TemporaryDirectory(dir=q)as d:
    p=Path(d)
    proposal=p/'catalog.json'
    proposal.write_text(json.dumps({'models':models},ensure_ascii=False))
    (p/'config.toml').write_text('model = "gpt-6.1-terra"\nmodel_catalog_json = '+json.dumps(str(proposal))+'\n')
    res=subprocess.run(['codex','debug','models'],env=dict(os.environ,CODEX_HOME=str(p)),capture_output=True,text=True,timeout=26)
    if res.returncode:
        print('catalog load failure',res.returncode,res.stderr.splitlines()[-1][:112]);sys.exit(1)
    a=json.loads(res.stdout)
    actual=a['models'] if isinstance(a,dict) else a
    match=[row for row in actual if row.get('slug')=='gpt-6.1-terra']
    assert len(match)==1
    x,y=target[0],match[0]
    assert all(y[k]==v for k,v in x.items()) and set(y)-set(x) in (set(),{'base_instructions'})
    print('CLI expansion',type(y.get('base_instructions')),len(y.get('base_instructions') or ''))
    proposal.replace(catalog)
Path(os.environ['ZR'],'protocol','model_metadata.json').write_text(json.dumps(dict(cli=version,provider='openai',model='gpt-6.1-terra',effort='medium',readback=True,
  model_hash=hashlib.sha256(json.dumps(target,sort_keys=True,ensure_ascii=False).encode()).hexdigest()),indent=2))
print('local official catalog verified',version,target[0]['slug'])
