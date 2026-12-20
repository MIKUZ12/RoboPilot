"""Offline regression checks. No Terra or simulator calls."""
from pathlib import Path
import json
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from benchmarks.robodojo.gpt.visual_wam.online import (
    RoboDojoGPTVisualWAMPolicy, _native_action, _GIVE_UP_REPROMPT,
    eef20d_to_robodojo_link6_16d, robodojo_link6_to_eef20d
)
from memory37 import read
from episode_history import ExecutionHistory, xyzg, turns
from terra_history import Terra, LivePlans, kp
from monitor_history import dojo_motion

HERE=Path(__file__).resolve().parent
R=HERE/"replay"
X=np.load(R/"evidence.npz", allow_pickle=False)
CAM={"head_camera":np.full((36,48,3),20,np.uint8)}
def native(tcp):
    return _native_action(eef20d_to_robodojo_link6_16d(tcp))

def canonical(obs):
    return robodojo_link6_to_eef20d(obs["left_ee_pose"],obs["right_ee_pose"],
                                     obs["left_ee_joint_state"],obs["right_ee_joint_state"])

def state(index):
    return dict(vision={"cam_head":{"color":CAM["head_camera"]}},
                state=native(X["tcp"][index]),
                instruction="Return after operating according to the cards",
                extra_info={"detailed_instruction":"## Description\nRead the cards.\n## Scoring\n- 0: Not yet\n- 100: Done"})

def test_offsets_all_measured_and_commanded():
    all_tcp=np.concatenate([X["tcp"],X["cmd_tcp"].reshape(-1,20)])
    for v,guess in zip(all_tcp,xyzg(all_tcp)):
        raw=native(v)
        truth=kp.snapshot(raw)
        np.testing.assert_allclose(canonical(raw),v,rtol=1e-5,atol=3e-6)
        for arm,x in zip(("left","right"),guess):
            np.testing.assert_allclose(truth[arm][0]*1000,x[:3],atol=.001,rtol=0)
            assert abs(np.clip(x[-1],0,1)-truth[arm][2]) < 1e-6

def test_no_fabricated_turn_at_cut():
    assert turns([60,48,34,34,36,35,38])==[]
    assert turns([60,48,34,34,36,35,51])==[(2,"low")]
    assert turns([0,1,0,3,2])==[]
    assert turns([100,79,80,98,80])==[(1,"low"),(3,"high")]

def put(h,u,n=32):
    h.sent(u//32,"WAM","requested motion, no contact labels",X["cmd_tcp"][u//32][:n])
    for t in range(u+1,u+n+1):h.observe(X["tcp"][t],CAM)
    h.finish()

def test_observation_clock_and_no_future():
    h=ExecutionHistory()
    h.observe(X["tcp"][0],CAM)
    message=[{"type":"text","text":"CURRENT"}]
    assert h.attach(message,0) is message
    put(h,0)
    raw=h.evidence()
    assert raw is h.evidence() and raw[0]["through"]==32
    assert all(x["t"]<=32 for x in raw[0]["panels"])
    with pytest.raises(ValueError):h.attach(message,1)
    live=message+[{"type":"image_url","image_url":{"url":"original"},"camera_name":"vlm_tshape"}]
    a=h.attach(live,1);b=h.attach(live,2)
    assert a[1]["image_url"]==b[1]["image_url"] and h.tick==32
    assert a[-1] is live[-1] and a[-2] is live[-2] and len(live)==2
    assert len(h.records)==1 and h.blocks==1
    before=hashlib.sha256(raw[2]).hexdigest()
    put(h,32)
    assert hashlib.sha256(raw[2]).hexdigest()==before!=h.evidence()[0]["jpeg_sha256"]
    assert raw[0]["records"][-1]["end"]==32
    empty=ExecutionHistory()
    assert empty.evidence() is None and not empty.records and empty.tick==-1

def test_truncation_and_wrong_order():
    h=ExecutionHistory()
    h.observe(X["tcp"][0],CAM)
    with pytest.raises(RuntimeError):h.observe(X["tcp"][1],CAM)
    h.sent(0,"WAM","outstanding",X["cmd_tcp"][0])
    with pytest.raises(RuntimeError):h.sent(1,"WAM","duplicate",X["cmd_tcp"][0])
    for i in range(1,8):h.observe(X["tcp"][i],CAM)
    with pytest.raises(RuntimeError):h.finish()
    with pytest.raises(RuntimeError):h.evidence()
    h.finish(terminal=True)
    assert h.records[-1]["observed"]==7 and h.records[-1]["issued"]==32
    assert h.evidence()[0]["through"]==7

def test_motion_crossing_224_is_one_turn():
    h=ExecutionHistory()
    h.observe(X["tcp"][0],CAM)
    for j in range(7):put(h,j*32)
    assert h.tick==224
    assert not any(t==224 for t,*_ in h.evidence()[0]["recent_z_turns"])
    put(h,224)
    assert sum(t==224 for t,*_ in h.evidence()[0]["recent_z_turns"])==1

def test_compact_missing_wrist_views():
    h=ExecutionHistory(span=64,records=3,panels=5)
    h.observe(X["tcp"][0],CAM)
    for j in range(10):put(h,32*j)
    m,text,image=h.evidence()
    assert len(h.frames)==65 and len(h.records)==3
    assert len(m["panels"])<=5 and m["through"]==320 and m["visual_start"]==256
    assert all(256<=r["t"]<=320 for r in m["panels"])
    assert cv2.imdecode(np.frombuffer(image,np.uint8),1).shape==(780,1480,3)
    assert "B9 WAM" in text and "B5 WAM" not in text

def test_public_case_integrity():
    m=read(R/"history.json")
    g=read(R/"recommendation.json")
    assert g["model"]=="gpt-6.1-terra" and g["calls"]==1 and g["executed"] is False
    assert g["images"]==[["execution_history",hashlib.sha256((R/"history.jpg").read_bytes()).hexdigest()],
                         ["vlm_tshape",hashlib.sha256((R/"live.jpg").read_bytes()).hexdigest()]]
    assert m["text_sha256"]==hashlib.sha256((R/"history.txt").read_bytes().rstrip(b"\n")).hexdigest()
    assert len(m["records"])==10 and m["records"][-1]["end"]==320
    assert m["records"][-2]["route"]=="KEYPOSE"
    assert m["records"][-1]["L"]["dxyz"][2] < -110
    assert "repeated" in g["guidance"]["check"]["condition"].lower()
    assert g["guidance"]["check"]["effect"]=="uncertain"

class StubPlanner:
    def __init__(self,route):
        self.guidance_schema={"properties":{}}
        self.decision=10
        self.calls=[]
        self.saved=[]
        self.episode_summary={"status":"running"}
        self.route=iter(route)
    def set_episode_context(self,**kw): pass
    def save_execution_frame(self,*x):return "present"
    def record_wam_chunk(self,*,chunk):self.saved.append(dict(chunk))
    def predict(self,image,instruction,**kwargs):
        self.calls.append(kwargs)
        self.decision+=1
        g=read(R/"recommendation.json")["guidance"]
        if next(self.route)=="abstain":
            g=dict(g,mode="give_up",route="WAM",program=[],subtask="unknown",
                   coarse_trajectories=dict(left=None,right=None))
        return g

def setup(tmp_path,results):
    p=StubPlanner(results)
    a=Terra.__new__(Terra)
    RoboDojoGPTVisualWAMPolicy.__init__(a,p,None,default_task="press_by_number")
    a.folder=tmp_path
    a.live=LivePlans()
    a.prev=None
    a.past=ExecutionHistory()
    a.hybrid=True
    a.issued=8
    a.measured=None
    a.lookup=False
    a.selected=0
    a.rawstate=state(320)["state"]
    a.update_obs(state(320))
    a.compiled=kp.compile_program(kp.snapshot(a.rawstate),read(R/"recommendation.json")["guidance"]["program"])
    return a,p

def test_same_observation_reask_then_direct(tmp_path):
    a,p=setup(tmp_path,["abstain","repair"])
    assert a.plan() is None
    assert p.calls[0]["reconsider"] is None and p.calls[1]["reconsider"]==_GIVE_UP_REPROMPT
    assert [v["frame_index"] for v in p.calls]==[0,0] and a.past.tick==0
    assert p.saved[0]["returned_steps"]==0 and p.saved[0]["planner_rejected"]
    assert a.chunk["controller"]=="KEYPOSE" and a.past.blocks==0
    steps=a.returned(a.direct)
    assert len(steps)==32
    first=kp.snapshot(a.rawstate)["left"][0]
    path=np.stack([first]+[kp.snapshot(x)["left"][0] for x in steps])
    assert .116 < path[-1,2]-path[0,2] < .12
    assert np.abs(np.diff(path,axis=0)).max()<=.0121
    assert np.min(np.diff(path[:,2]))>=-1e-5
    assert a.applied["schedule"]["planned_ticks"]==20
    assert a.applied["schedule"]["hold_ticks"]==12
    assert p.episode_summary["status"]=="running"

def test_three_abstentions_single_hold_then_replan(tmp_path):
    a,p=setup(tmp_path,["abstain"]*3+["repair"])
    assert a.plan() is None
    assert a.guidance["route"]=="HOLD"
    assert [v["reconsider"] for v in p.calls]==[None,_GIVE_UP_REPROMPT,_GIVE_UP_REPROMPT]
    assert len(p.saved)==2 and p.episode_summary["give_up_reprompts"]==3
    cmd=a.returned(a.direct)
    assert len(cmd)==1 and a.past.tick==0
    np.testing.assert_allclose(canonical(cmd[0]),X["tcp"][-1],atol=2e-6)
    a.update_obs(state(320))
    m=dojo_motion([X["tcp"][-1]]*2,[canonical(cmd[0])],read(tmp_path/"input_0012.json"))
    assert m["left"]["mm"]==[0.,0.,0.]
    assert a.plan() is None
    assert a.past.tick==1 and p.calls[-1]["frame_index"]==1
    assert a.past.records[-1]["route"]=="HOLD" and a.past.records[-1]["observed"]==1
    assert p.calls[-1]["previous_execution"]["observations_after_return"]==1
    assert a.chunk["controller"]=="KEYPOSE" and len(a.direct)==32
    assert p.episode_summary["status"]=="running"


def test_recorder_hold_then_keypose_partial_close(tmp_path,monkeypatch):
    """Run the worker's real recorder + native transforms over a scripted transport.

    No simulator, model or motion claim. Observations are repeated to exercise
    the 1,32 command layout and a terminal truncation to five observed controls.
    """
    from adapter37 import adapter
    from terra_history import build_task_recipe
    import recorder_history as r
    task="press_by_number"
    folder=tmp_path/"trials"/"case"/task
    folder.mkdir(parents=True)
    (folder/"read.json").write_text("{}")
    a,p=setup(folder/"terra",["abstain"]*3+["repair"])
    a.past=ExecutionHistory()
    a._task_name=task
    p.client=SimpleNamespace(close=lambda:None)
    p.finish_episode=lambda **kwargs:None
    sample=state(320)
    for cam in ("cam_head","cam_left_wrist","cam_right_wrist"):
        sample["vision"][cam]={"color":np.arange(36*48*3,dtype=np.uint8).reshape(36,48,3)}
    def get0(i):return (i,task,"case",sample,False)
    def req(i):return (i,task,"case",None,True)
    trace=[get0(0),req(0),get0(1),req(1)]+5*[get0(2)]
    class AllDelivered(Exception):pass
    sent=[]
    class Loop:
        used=False
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def accept(self):
            if self.used:raise AllDelivered
            self.used=True
            return self
        def recv(self):
            if trace:return trace.pop(0)
            raise EOFError
        def send(self,output):
            assert output is not None
            sent.append(output)
    monkeypatch.setenv("DE",str(tmp_path))
    monkeypatch.setenv("SOCKET","in-memory")
    monkeypatch.setattr(r,"Listener",lambda *args:Loop())
    api=adapter()
    monkeypatch.setattr(r,"runtime",lambda:(None,api,None,None,lambda *args:a,
                                         lambda device:None,build_task_recipe))
    with pytest.raises(AllDelivered):
        r.serve(None)
    assert [len(x) for x in sent]==[1,32]
    assert not (folder/"policy_error").exists()
    records=read(folder/"blocks.json")
    assert [(b["begin"],b["requested"],b["observed"],b["route"]) for b in records]==[
          (0,1,1,"HOLD"),(1,32,5,"KEYPOSE")]
    data=np.load(folder/"public_variable.npz")
    assert data["tcp"].shape==(7,20)
    assert data["requested_offsets"].tolist()==[0,1,33]
    assert data["observed_offsets"].tolist()==[0,1,6]
    assert data["control"].shape==(33,20) and data["cmd_tcp"].shape==(33,20)
    assert a.past.records[-1]["observed"]==5
    assert not (folder/"first.json").exists()
