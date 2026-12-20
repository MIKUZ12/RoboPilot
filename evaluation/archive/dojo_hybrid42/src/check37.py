"""Require native terminal record, public observations and three source streams before scoring a trial."""
from memory37 import *
import re,numpy as np,cv2,sys
def verify(folder,dp):
    tag=folder.parent.name;task=folder.name
    c=read(folder/'read.json')
    assert tag.endswith('_a'+str(c['attempt'])) and c['task']==task
    assert not (folder/'policy_error').exists()
    records=list((dp/'eval_result/RoboDojo'/task/'OpenWAM/arx_x5'/('0_'+tag)).glob('*/_result.json'))
    assert len(records)==1,records
    f=records[0];row=read(f)['details']
    assert list(row)==['0']
    layout=c['layout'];row=row['0'];assert row['layout_id']==layout and not row.get('error') and type(row['success'])==bool
    text=(folder/'sim.log').read_text(errors='replace')
    assert not any(s in text for s in ('unhandled exception during reset/run_eval','ERROR_DEVICE_LOST','Camera observation capture failed'))
    ix=[(int(a),int(b)) for a,b in re.findall(r'env0 step:\s*(\d+)\s*/\s*(\d+)',re.sub(r'\x1b\[[0-9;]*m','',text))]
    steps,limit=ix[-1]
    assert ix==[(i,limit) for i in range(1,steps+1)]
    b=read(folder/'blocks.json')
    x=np.load(folder/'public.npz')
    assert len(b)==(steps+31)//32 and x['control'].shape==(len(b),32,20)
    assert x['obs'].shape==(steps,20),(x['obs'].shape,steps)
    assert np.isfinite(x['obs']).all() and np.isfinite(x['control']).all()
    ctx=[json.loads(r) for r in (folder/'context.jsonl').read_text().splitlines()]
    card,=c['bank']
    assert c['version']==min(2,c['attempt']-1) and c['previous_score']==(card['last'] or {}).get('score')
    assert c['slot'] in tag and c['hybrid'] and c['attempt'] in (1,2,3) and c['eligible'] and c['test'] is None and card==load(c['slot'],c['version']) and c['column']=='solo'
    assert ctx and all(q['bank_digest']==c['digest']==digest(c['bank']) and q['count']==len(card['results'])==c['version'] and
        q['version']==c['version']==card['version'] and q['score']==c['previous_score'] and q['knowledge']==digest(card) for q in ctx)
    calls=[json.loads(line) for line in (folder/'access.jsonl').read_text().splitlines()]
    assert calls and ((calls[0]['index']==1 and calls[0]['uid']) if c['column']=='read' else not any(t['uid'] or t['index'] for t in calls))
    assert len(b) and b[0]['route']=='WAM' and not b[0]['execution']['permission']
    prior=None
    for i,block in enumerate(b):
        assert block['review_use'] in ('use','revise','defer') and isinstance(block['review_cue'],str)

        d=block['decision']
        assert block['frame']==i and block['seed']==(42+i if block['route']=='WAM' else None) and d in [q['decision'] for q in ctx]
        plan=read(folder/'terra'/f'input_{d:04d}.json')
        assert plan['frame']==d and block['route']==plan['route']==block['execution']['route']
        assert block['execution']['demo']==block['execution']['next_demo']==0 and block['execution']['check']['lesson'] in ('none',*[r['id'] for r in card['lessons']])
        direct=block['route']=='KEYPOSE'
        assert block['execution']['previous']==prior
        assert any(u['decision']==d and u['index']==block['execution']['demo'] for u in calls)
        if direct:
            assert c['hybrid'] and i and block['execution']['permission'] and 1<=len(block['execution']['program'])<=4
            assert all(p['entity']=='KEYPOSE' for seg in plan['segments'] if seg for p in seg['segments'])
        else:assert block['route']=='WAM' and not block['execution']['program']
        prior=block['route']
        path=next((folder/'terra/episode_0000').glob(f'decision_{d:04d}_*.json'))
        state=read(path)
        assert state['model']=='gpt-6.1-terra' and state['coordinate_frame']=='vlm_tshape'
    vids=[]
    for cam in ['head','left_wrist','right_wrist']:
        p,=list(f.parent.glob(f'episode_0000000_cam_{cam}_*.mp4'))
        v=cv2.VideoCapture(str(p))
        n=0;first=None;change=False
        while True:
            ok,im=v.read()
            if not ok:break
            if not n:first=im.copy()
            if not change and cv2.absdiff(first,im).max()>16:change=True
            n+=1
        v.release()
        assert n and change and first.std()>2 and abs(n-steps)<=1,(cam,n,steps)
        vids.append(dict(camera=cam,n=n,sha=sha(p),path=str(p),width=first.shape[1],height=first.shape[0]))
    assert len(set(v['n'] for v in vids))==1
    return dict(task=task,tag=tag,slot=c['slot'],column=c['column'],hybrid=c['hybrid'],
        direct=sum(e['route']=='KEYPOSE' for e in b),sources=sorted({u['uid'] for u in calls if u['uid']}),layout=layout,success=row['success'],score=row['score'],steps=steps,limit=limit,attempt=c['attempt'],chunks=len(b),
        context=c['digest'],count=len(c['bank']),raw=str(f),raw_sha=sha(f),frames=vids[0]['n'],videos=vids,
        observation_sha=sha(folder/'public.npz'),blocks_sha=sha(folder/'blocks.json'))
if __name__=='__main__':
    folder=Path(sys.argv[1])
    for _ in range(75):
        if (folder/'blocks.json').exists():break
        time.sleep(1)
    result=verify(folder,Path(os.environ['DP']))
    write(folder/'scored.json',result)
    print('record complete',result['task'],result['attempt'])
