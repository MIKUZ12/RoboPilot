"""Cold-start RH16. Policy-facing code accepts only current sensing and a fixed operation intent."""
from dataclasses import dataclass
import numpy as np
import torch
from open_wam.models.common.flow_inference import build_action_flow_match_inference_scheduler
from open_wam.evals.video_artifacts import decode_latent_video_chunks,to_uint8
from wan_v2_network import encode
from wan_v2_spatial import Intent,features_for_spatial_samples,sample_video
from wan_v2_train_geometry import pad_positions,project
from wan_v2_event_contract import condition_path, project_expanded


@dataclass(frozen=True)
class Operation:
    object_id: str|None
    path: tuple
    terminal: str
    coordinate_contract: str = 'v2-image'

    @classmethod
    def from_record(cls,record):
        p=np.asarray(record['path'],np.float32)
        contract=record.get('coordinate_contract','v2-image')
        if contract not in ('v2-image','v2-event-expanded') or p.shape!=(32,2):
            raise ValueError('invalid operation coordinate contract or path shape')
        if contract=='v2-event-expanded':
            condition_path(p,spatial_samples=True)
        elif ((p<0)|(p>127)).any() or not np.isfinite(p).all():
            raise ValueError('operation path must be 32 in-image spatial points')
        if record['terminal'] not in ('OPEN','CLOSE'):raise ValueError('terminal grip')
        return cls(record['object'],tuple(map(tuple,p)),record['terminal'],contract)


class LocalRuntime:
    def __init__(self,cfg,pipe,video,action):
        self.cfg=cfg;self.pipe=pipe;self.video=video;self.action=action
        self.device=next(video.parameters()).device

    @torch.no_grad()
    def predict(self,views,q,mask,camera,operation,seed=173):
        if mask.shape!=(128,128) or q.shape!=(8,):raise ValueError('expected current target mask and proprio')
        expanded=operation.coordinate_contract=='v2-event-expanded'
        project_geometry=project_expanded if expanded else project
        points,valid=project_geometry(pad_positions(q),*camera)
        def tensor(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=self.device)[None]
        cond=Intent(tensor(features_for_spatial_samples(operation.path)),tensor(mask[None]),tensor([operation.terminal=='OPEN',operation.terminal=='CLOSE']),
                    tensor(q),tensor(points),tensor(valid))
        rgb={k:torch.from_numpy(np.ascontiguousarray(v)[None,None]) for k,v in zip(self.cfg.data.camera_names,views,strict=True)}
        def sample(shape,offset,dtype):
            return torch.randn(shape,device=self.device,dtype=dtype,generator=torch.Generator(device=self.device).manual_seed(seed+offset))
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            anchor=encode(self.pipe,rgb,self.device)
            noise=sample((1,48,4,8,16),0,anchor.dtype)
            z,kv=sample_video(lambda x,t,capture:self.video(anchor,x,t,cond,capture=capture),noise)
            a=sample((1,16,7),1,torch.float32)
            scheduler=build_action_flow_match_inference_scheduler(training_config=self.cfg.training,inference_config=self.cfg.inference)
            assert len(scheduler.timesteps)==20
            for t in scheduler.timesteps:
                flow=self.action(a,t.to(self.device).expand(1,16),cond.state,kv)
                a=scheduler.step(flow,t,a)
            clean=torch.cat((anchor,z),2)
            generated=np.concatenate([to_uint8(decode_latent_video_chunks(self.pipe,[view.contiguous()],decode_device=self.device))
                                      for view in clean.chunk(2,-1)],axis=2)
        return a[0].float().cpu().numpy(),clean.detach(),generated


class OracleMask:
    """Optional explicitly privileged perception group. Does not read object position or contacts."""
    def __init__(self,sim):
        self.sim=sim
        m=sim.model
        self.owner=[m.body_id2name(int(k)) or '' for k in m.geom_bodyid]

    def mask(self,instance):
        import mujoco
        from robosuite.utils.camera_utils import get_camera_segmentation
        if instance is None:return np.zeros((128,128),bool)
        ids=[i for i,body in enumerate(self.owner) if body==instance or body.startswith(instance+'_')]
        if not ids:raise ValueError(f'Unknown geom identity {instance}')
        s=get_camera_segmentation(self.sim,'agentview',128,128)
        return (s[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(s[...,1],ids)
