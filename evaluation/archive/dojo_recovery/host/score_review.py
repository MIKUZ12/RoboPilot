"""Reward is exposed only once the native episode has closed. Test can never write to skills."""
from stage import DL,E,DE,DH,DP
from memory37 import sha,read,write,digest,load,cardpath,points,rubric
from review37 import measure,images
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,json,time,sys,re,base64,traceback
PRIOR=Path(os.environ['PRIOR'])
def facts(res):
    raw=Path(res['raw']);assert sha(raw)==res['raw_sha']
    row=read(raw)['details']['0']
    assert (row['layout_id'],row['success'],row['score'])==(res['layout'],res['success'],res['score']) and not row.get('error')
    return dict(success=res['success'],score=points(res),steps=res['steps'],limit=res['limit'])
def handle(folder):
    from check37 import verify
    res=read(folder/'scored.json');assert res==verify(folder,DP)
    task=res['task'];att=res['attempt']
    assert att in (1,2,3)
    mem=read(folder/'read.json')
    previous=load(task,att-1)
    assert mem['bank']==[previous]
    log=measure(folder,res);write(folder/'evidence.json',log)
    outcome=facts(res)
    card=previous
    assert att==3 and res['layout']==3
    assert read(DE/'freeze.json')['versions'][task]==digest(previous)
    assert not (DE/'skills'/task/'v3').exists()
    write(DE/'decisions'/task/(str(att)+'.json'),dict(task=task,attempt=att,score_sha=sha(folder/'scored.json'),
        tag=res['tag'],layout=res['layout'],success=outcome['success'],score=outcome['score'],updated=att<3,
        previous_digest=digest(previous),next_digest=digest(card),finished=time.time()))
    print('committed',task,att,flush=True)
if __name__=='__main__':handle(Path(sys.argv[1]))
