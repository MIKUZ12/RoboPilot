from pathlib import Path
import json,os,hashlib
Y=Path(__file__).resolve().parent
E=Path(os.environ['RP_PROJECT'])
X=Path(os.environ['ZR'])
MODE='terra'
TERRA=True
DATA=E/'robopilot_rt37_shared'
BASE=E/'rt37_terra'
HOME=E.parent
T=Path(os.environ['RT_INSTALL'])
W=X
TR=Path(os.getenv('ZCACHE',str(X/'cache/train')))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,data):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    part=path.with_name(path.name+f'.{os.getpid()}.part')
    part.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    part.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
tasks=sorted({v['task'] for v in read(X/'protocol/cases.json')})
assert len(tasks)==len(set(tasks))==50
ARMS=('left','right')
CAMS=('head_camera','left_camera','right_camera')
