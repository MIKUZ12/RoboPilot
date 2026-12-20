"""Use a bounded host transport pool for independent, ephemeral Terra conversations.
All events are routed by thread id and the upstream client checks turn ids as well.
No server-side tool calls, no shared message history and no shared skill directories.
"""
import os,threading,queue,atexit,json,shutil,time
from pathlib import Path
N=int(os.getenv('RP_HUBS','4'))
mounts=[None]*N
locks=[threading.RLock() for i in range(N)]
orig=None
pick=threading.local()
class Hub:
    def __init__(self,n):
        from .planner import Planner
        class Owner(Planner):
            def _launch(self):orig(self)
        self.n=n
        self.lanes={}
        self.lock=threading.RLock()
        self.client=Owner(Path(os.environ['ZH'])/'private'/'servers'/str(n)/str(time.time_ns()))
        self.t=self.client.transport
        self.process=self.t.process
        self.dead=False
        threading.Thread(target=self.serve,daemon=True).start()
    def serve(self):
        try:
            while not self.dead:
                try:event=self.t.next_event(60)
                except TimeoutError:continue
                if event.get('method') and 'id' in event:
                    self.t.reject_request(event);continue
                p=event.get('params') or {}
                if not isinstance(p,dict):continue
                ident=p.get('threadId')
                if not ident:continue
                with self.lock:v=self.lanes.get(ident)
                if v is not None:v.incoming.put(event)
        except BaseException as e:
            if not self.dead:print('RECONNECT',self.n,type(e).__name__,flush=True)
        finally:
            self.dead=True
            with self.lock:
                for k in list(self.lanes):self.lanes[k].incoming.put(EOFError('Terra transport offline'))
                self.lanes.clear()
    def close(self):
        self.dead=True
        self.client.close()
        atexit.unregister(self.client.close)
class Lane:
    def __init__(self,hub):
        self.hub=hub
        self.process=hub.process
        self.incoming=queue.Queue()
        self.thread=None
    def request(self,method,params,timeout_s):
        if method=='thread/start':
            assert not self.thread
            assert Path(params['cwd']).resolve().is_relative_to(Path(os.environ['ZH'])/'private')
            assert params['model']=='gpt-6.1-terra' and params['config']['model_reasoning_effort']=='medium'
            response=self.hub.t.request(method,params,timeout_s)
            ident=response['thread']['id']
            with self.hub.lock:
                assert ident and ident not in self.hub.lanes
                self.thread=ident
                self.hub.lanes[ident]=self
            return response
        if method not in ('turn/start','thread/unsubscribe'):raise ValueError('unapproved method')
        assert self.thread and params['threadId']==self.thread
        try:return self.hub.t.request(method,params,timeout_s)
        finally:
            if method=='thread/unsubscribe':self.close()
    def next_event(self,timeout_s):
        try:a=self.incoming.get(timeout=timeout_s)
        except queue.Empty:raise TimeoutError('Timed out waiting for a Terra turn event')
        if isinstance(a,BaseException):raise a
        assert a['params']['threadId']==self.thread
        return a
    def reject_request(self,event):self.hub.t.reject_request(event)
    def close(self):
        if self.thread:
            with self.hub.lock:
                assert self.hub.lanes.get(self.thread) is self or self.hub.dead
                self.hub.lanes.pop(self.thread,None)
                self.thread=None
            self.incoming=queue.Queue()
def attach(self):
    ix=getattr(pick,'slot',threading.get_ident()//4096)%N
    with locks[ix]:
        server=mounts[ix]
        if not server or server.dead or server.process.poll() is not None:
            if server:server.close()
            mounts[ix]=server=Hub(ix)
        self.transport=Lane(server)
def enable():
    global orig
    from .planner import Planner
    assert orig is None
    orig=Planner._launch
    Planner._launch=attach
def close():
    for m in mounts:
        if m:m.close()
