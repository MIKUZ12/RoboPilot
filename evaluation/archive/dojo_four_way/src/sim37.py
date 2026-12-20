"""Fresh A800 simulation and native evaluator. No changes to task predicates."""
from pathlib import Path
import os,runpy,sys
from multiprocessing.connection import Client
if os.getenv("RP_NATIVE")=="1":
    import torch
    torch.ones(1,device='cuda:0').item()
    from isaacsim import SimulationApp
    native_init=SimulationApp.__init__
    def native_start(self,*args,**kw):
        native_init(self,*args,**kw)
        global stand_layer,diag
        import faulthandler
        diag=open(Path(os.environ['H20_OUT'])/'preframe.log','a')
        faulthandler.dump_traceback_later(240,repeat=True,file=diag)
        from asset_override import apply_assets
        stand_layer=apply_assets(Path(os.environ['H20_OUT'])/'assets.json')
        import warp
        warp.init()
        print("Native camera, CUDA interop",warp.from_torch(torch.ones(1,device='cuda:0')).device,flush=True)
    SimulationApp.__init__=native_start
else: raise RuntimeError("A800 native simulation required")
from client_server.ws.model_client import WsModelClient
from env.seed_manager.seed_manager import SeedManager
old_init=SeedManager.init_eval
def select(self,*a,**kw):
    old_init(self,*a,**kw)
    slot=int(os.environ['RP_LAYOUT'])
    assert Path(self.seed_info[slot]['scene_layout']).name==f'{self.task_name}_{slot}.json'
    assert slot in self.seed_list
    self.seed_list=[slot];self.idx=0;self.ed_idx=1
    import audit_events
    audit_events.attach()
SeedManager.init_eval=select

def init(self,*args,**kw):
    self.rpc=Client(os.environ['SOCKET'])
    self.i=0
def call(self,func_name,obs=None,**kw):
    if func_name=='reset':
        self.i=0
    elif func_name=='update_obs_batch':
        if self.i==0:
            import faulthandler
            faulthandler.cancel_dump_traceback_later()
        assert len(obs)==1
        self.rpc.send((self.i,os.environ['RP_TASK'],os.environ['TAG'],obs[0],False))
    elif func_name=='get_action_batch':
        self.rpc.send((self.i,os.environ['RP_TASK'],os.environ['TAG'],None,True))
        result=self.rpc.recv()
        if result is None:raise SystemExit('inference error')
        self.i+=1
        import numpy as np
        return [[{k:np.asarray(v,dtype=np.float32) for k,v in step.items()} for step in result]]
    else: raise ValueError(func_name)
WsModelClient.__init__=init
WsModelClient.call=call
WsModelClient.close=lambda self:self.rpc.close()
runpy.run_module("benchmarks.robodojo.eval_client",run_name="__main__",alter_sys=True)
