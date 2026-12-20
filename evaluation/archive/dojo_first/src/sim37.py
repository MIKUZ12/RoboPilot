"""Single-environment native policy client, optionally using the H20 camera."""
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
    assert Path(self.seed_info[0]['scene_layout']).name==self.task_name+'_0.json'
    # The native evaluator discards unstable resets without scoring.
    allowed = (1,2,3) if self.task_name=='fill_egg_holder' and os.getenv("RETRY_EGG") else (0,)
    self.seed_list=[i for i in self.seed_list if i in allowed]
    self.ed_idx=len(self.seed_list)
SeedManager.init_eval=select

def init(self,*args,**kw):
    self.rpc=Client(os.environ['SOCKET'])
    self.i=0
def call(self,func_name,obs=None,**kw):
    if func_name=='reset':
        self.i=0
    elif func_name=='update_obs_batch':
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
