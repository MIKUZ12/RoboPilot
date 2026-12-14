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
else:
    boot = Path(os.environ['B'])/'boot.py'
    exec(compile(boot.read_text().split('import suite_adapters')[0],str(boot),'exec'))
    # Treat empty authored UV arrays as missing, preserving the original mesh and material.
    if 'insert_tubes' in sys.argv or 'press_by_number' in sys.argv:
        original_install=SimulationApp.__init__
        def install_uv(self,*args,**kw):
            original_install(self,*args,**kw)
            import inspect,raster
            src=inspect.getsource(raster.geometry)
            assert 'if t.ndim != 2' in src
            exec(src.replace('if t.ndim != 2','if t.size == 0 or t.ndim != 2'),vars(raster))
            if 'press_by_number' in sys.argv:
                # Resolve the USD diffuse connection, including Blender's generic Image_Texture.
                src=inspect.getsource(raster.material)
                src=src.replace('if mat:', """if mat:
        diffuse={c.GetPrimPath() for node in Usd.PrimRange(mat.GetPrim(), Usd.TraverseInstanceProxies())
                     if node.HasAttribute("inputs:diffuseColor")
                     for c in node.GetAttribute("inputs:diffuseColor").GetConnections()}""")
                src=src.replace('elif key != "inputs:diffuse_texture"', 'elif p.GetPath() not in diffuse and key != "inputs:diffuse_texture"')
                exec(src,vars(raster))
        SimulationApp.__init__=install_uv
if os.getenv("RP_TRACE"):
    orig_trace=SimulationApp.__init__
    def install_trace(self,*args,**kw):
        orig_trace(self,*args,**kw)
        runpy.run_path(str(Path(os.environ["R"])/"robopilot/dojo_trace.py"))
    SimulationApp.__init__=install_trace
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

def init(self,**kw):
    self.rpc=Client(os.environ['SOCKET'])
    self.i=0
def call(self,func_name,obs=None,**kw):
    if func_name=='reset':
        self.i=0
    elif func_name=='update_obs_batch':
        assert len(obs)==1
        if os.getenv("RP_TERRA") and getattr(self,'current',None) is not None:
            self.rpc.send((self.i,os.environ['RP_TASK'],self.current,False))
        self.current=obs[0]
    elif func_name=='get_action_batch':
        if os.getenv("RP_TERRA"):
            self.rpc.send((self.i,os.environ['RP_TASK'],self.current,True))
            self.current=None
        else:self.rpc.send((self.i,self.current))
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
