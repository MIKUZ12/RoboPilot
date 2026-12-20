"""CPU checks for both route branches. No rollout or planner sample."""
import os,numpy as np,tempfile
from pathlib import Path
from rt37_jitter_eval.keypose import *
from rt37_jitter_eval.kinematics import project
from rt37_jitter_eval.evidence import jaw
from rt37_jitter_eval.steering import twin_motion
from rt37_jitter_eval.common import read,X
def test_roundtrip():
    pub=dict(K=np.array([[358.64,0,160],[0,358.64,120],[0,0,1.]]),E=np.array([[1,0,0,.032],[0,-.8,-.6,.45],[0,.6,-.8,1.35]]),
             state=np.array([-.13,-.15,.88,.6,0,0,.8,.8,.08,-.08,.92,.8,0,.6,0,.3]))
    xyz,uv=project(pub)
    for i,(pos,r,g) in enumerate(state(pub)):
        assert np.allclose(pos,xyz[i])
        assert np.allclose(plane(pub,*uv[i],pos[2]),pos)
        assert np.allclose(pose(pos,r,g),pub['state'][8*i:8*i+8])
        assert np.allclose(uv[i],camera(pub,pos),atol=1.e-6)
    a=dict(frame='delta_mm',xyz=[16,12,0],turn_deg=[0,0,25],open=0)
    b=dict(frame='head_z',xyz=[*uv[1],xyz[1,2]],turn_deg=None,open=None)
    program=[dict(ticks=4,left=a,right=None),dict(ticks=3,left=None,right=b)]
    moves,d=compile_program(pub,program)
    assert np.allclose(moves[:,8:],pub['state'][8:])
    assert np.allclose(jaw(moves)[-1,0],xyz[0]+[.016,.012,0])
    assert d['hold']==21 and moves[-1,7]==0
    assert np.max(np.linalg.norm(np.diff(jaw(moves),axis=0),axis=2))<=.0120001
    assert np.max(abs(np.diff(moves[:,[7,15]],axis=0)))<=.100001
    direct=dict(route='KEYPOSE',subtask='adjust',targets=[],program=program)
    validate(direct,1,{},public_packet(pub))
    for case in [dict(program=[]),dict(program=[dict(ticks=1,left=None,right=None)])]:
        try:validate({**direct,**case},1,{},public_packet(pub))
        except ValueError:pass
        else:raise AssertionError(case)
    try:validate(direct,0,{},public_packet(pub))
    except ValueError:pass
    else:raise AssertionError('must start WAM')
    cmd,det=compile_program(pub,[dict(ticks=32,right=None,left=a)]*3)
    assert len(det['schedule'])==1 and len(cmd)==32
    assert np.array_equal(compile_program(public_packet(pub),program)[0],moves)
    active={arm:dict(entities=[]) for arm in ARMS}
    receipt=twin_motion([pub['state']]+list(moves),moves,dict(active=active,fallbacks={}),[uv]*33)
    assert receipt['left']['mm']==[20.,20.,0.] and receipt['right']['mm']==[0.,0.,0.]
    print('PASS EE offsets, WXYZ, projection, jaw limits, mode enforcement, hold, receipt, budget')
def test_pool():
    import pool37 as p
    from concurrent.futures import ThreadPoolExecutor
    with tempfile.TemporaryDirectory() as d:
        p.Q=Path(d)/'temp.sqlite'
        pool=p.Pool()
        def simulate(i):
            key=str(i);run='lane'+key
            result=pool.req(dict(id=key,kind='next'),run)
            assert result==pool.req(dict(id=key,kind='next'),run)
            if 'case' in result:pool.req(dict(id=key+'d',kind='done',case=result['case']),run)
            return result
        with ThreadPoolExecutor(12) as wr:cases=list(wr.map(simulate,range(520)))
        assert set(p.specs)=={e['case'] for e in cases if 'case' in e}
        assert sum(k.get('stop',False) for k in cases)==20
        pool.db.close()
    print('PASS frozen 500 with duplicates and parallel lanes')
if __name__=='__main__':test_roundtrip();test_pool()
