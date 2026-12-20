"""Isolated frozen 193340 adapter, Isaac A800 only. Never edits its upstreams."""
from pathlib import Path
import os,shutil,hashlib,json,ast
DL,E,DE,DH,DP,DT=[Path(os.environ[k]) for k in ('DL','E','DE','DH','DP','DT')]
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d,readonly=True):
    if type(d)!=bytes:d=(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    p.parent.mkdir(parents=True,exist_ok=True)
    if readonly and p.exists():assert d==p.read_bytes(),p
    else:
        t=p.with_suffix(p.suffix+'.tmp')
        t.write_bytes(d);t.replace(p)
