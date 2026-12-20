from .common import *
import time,uuid
import threading
slot=threading.local()
def call(kind,**kw):
    d=X/'stations'/getattr(slot,'lane',os.getenv('LANE'))
    d.mkdir(parents=True,exist_ok=True)
    p=d/'in.json'
    uid=uuid.uuid4().hex
    write(p,dict(id=uid,kind=kind,at=time.time(),**kw))
    q=d/'out.json'
    limit=time.monotonic()+1350
    while time.monotonic()<limit:
        try:
            obj=read(q)
            if obj['id']==uid:
                if 'fault' in obj:raise RuntimeError('host request failed: '+obj['fault'])
                return obj['result']
        except (json.JSONDecodeError,FileNotFoundError):pass
        time.sleep(.24 if kind=='plan' else .64)
    raise TimeoutError(kind)
def started(case,idx,steps):
    p=X/'stations'/os.environ['LANE']
    write(p/'progress.json',dict(case=case,chunk=idx,steps=steps,time=time.time()))
    if not (p/'started.json').is_file():
        write(p/'started.json',dict(case=case,chunk=idx,steps=steps,time=time.time()))
def exchange(out,case,idx,receipt,frame,pub):
    from .keypose import public_packet
    z=dict(case=case,chunk=idx,receipt=receipt,sha256=sha(frame))
    a=call('plan',**z,packet=public_packet(pub))
    assert a['meta']['sha256']==z['sha256']
    write(out/'plans'/f'{idx:03d}.json',dict(request=z,answer=a))
    return a
