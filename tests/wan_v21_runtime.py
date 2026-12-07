"""V2.1 fixed-operation API over the existing independent synchronized observation adapter."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from open_wam.models.common.flow_inference import build_action_flow_match_inference_scheduler
from wan_v2_network import encode
from wan_v2_spatial import sample_video
from wan_v2_event_contract import condition_path
from wan_v21_model import CLOSE, MODES, ComposableIntent, RoutedIntent, encode_subtasks
from v2_event_final_runtime import ResyncObservationAdapter


@dataclass(frozen=True)
class Operation:
    mode: str
    path: tuple | None
    object_id: str | None
    mode_valid: bool = True
    historical_terminal: str | None = None
    coordinate_contract: str = 'v2-event-expanded'
    subtask: str | None = None
    completion_kind: str = 'mode_default'

    def __post_init__(self):
        if (self.path is None) == (self.subtask is None):
            raise ValueError('operation requires exactly one PATH or SUBTASK')
        if self.subtask is not None and (not isinstance(self.subtask,str) or not self.subtask.strip()):
            raise ValueError('SUBTASK must be a non-empty local instruction')
        if self.completion_kind not in ('mode_default','fixture_result','detachment'):
            raise ValueError('unknown completion contract')
        if self.completion_kind == 'detachment' and self.mode != 'RELEASE':
            raise ValueError('detachment is a RELEASE contract')

    @property
    def intent_type(self):
        return 'SUBTASK' if self.subtask is not None else 'PATH'

    @property
    def terminal(self):
        if not self.mode_valid:
            return self.historical_terminal
        return 'CLOSE' if CLOSE[MODES.index(self.mode)] else 'OPEN'


def execute_wam(mode, path=None, object_id=None, *, sampled=False, subtask=None, completion_kind='mode_default'):
    if mode not in MODES or (object_id is not None and not isinstance(object_id,str)):
        raise ValueError('unknown operation Mode or malformed object ID')
    if mode != 'MOVE_OPEN' and not object_id:
        raise ValueError('object required for object interaction')
    if (path is None) == (subtask is None):
        raise ValueError('supply PATH or local SUBTASK')
    if subtask is not None:
        if not isinstance(subtask,str) or not subtask.strip() or sampled:
            raise ValueError('invalid local SUBTASK')
        return Operation(mode,None,object_id,subtask=subtask.strip(),completion_kind=completion_kind)
    feat=condition_path(path,spatial_samples=sampled)
    return Operation(mode,tuple(map(tuple,feat[:,:2]*127)),object_id,completion_kind=completion_kind)


def historical_operation(path, object_id, terminal):
    if terminal not in ('OPEN','CLOSE'):
        raise ValueError('Legacy Compatibility requires the original Terminal GRIP')
    xy=np.asarray(path,np.float32); condition_path(xy,spatial_samples=True)
    return Operation('MOVE_OPEN',tuple(map(tuple,xy)),object_id,False,terminal)


class ComposableRuntime:
    def __init__(self,cfg,pipe,video,action):
        self.cfg,self.pipe,self.video,self.action=cfg,pipe,video,action
        self.device=next(video.parameters()).device

    @torch.no_grad()
    def predict(self, observation, operation, *, seed=173, video_intent=None, action_intent=None):
        # The optional two overrides are isolated mechanism diagnostics, not the default policy input.
        if not np.all(observation.keypoint_valid):
            raise ValueError('invalid current gripper projection')
        def tensor(x,dtype=torch.float32):
            return torch.as_tensor(np.asarray(x),dtype=dtype,device=self.device)[None]
        mask=observation.mask if operation.object_id is not None else np.zeros((128,128),bool)
        common=(tensor(mask[None]),
              tensor([operation.terminal=='OPEN',operation.terminal=='CLOSE']),tensor(observation.proprio),
              tensor(observation.finger_uv),tensor(observation.keypoint_valid),
              tensor(MODES.index(operation.mode),torch.long),tensor(operation.mode_valid,torch.bool))
        if operation.intent_type == 'PATH':
            c=ComposableIntent(tensor(condition_path(operation.path,spatial_samples=True)),*common)
        else:
            if self.action.direct is not None and not hasattr(self.action.direct,'text_proj'):
                raise ValueError('initialize the V2.1 SUBTASK adapter before running a text operation')
            token,valid=encode_subtasks(self.pipe.visual_tower.frontend.reference_assets,(operation.subtask,),self.device)
            c=RoutedIntent(torch.empty((0,32,6),device=self.device),*common,tensor(True,torch.bool),token,valid)
        c.validate()
        vc=c if video_intent is None else video_intent
        ac=c if action_intent is None else action_intent
        vc.validate();ac.validate()
        rgb={k:torch.from_numpy(np.ascontiguousarray(v[None,None]))
             for k,v in zip(self.cfg.data.camera_names,observation.views,strict=True)}
        def noise(shape,dtype,offset):
            g=torch.Generator(device=self.device).manual_seed(seed+offset)
            return torch.randn(shape,device=self.device,generator=g,dtype=dtype)
        with torch.autocast('cuda',dtype=torch.bfloat16, cache_enabled=False):
            anchor=encode(self.pipe,rgb,self.device)
            z,kv=sample_video(lambda x,t,capture:self.video(anchor,x,t,vc,capture=capture),
                              noise((1,48,4,8,16),anchor.dtype,0))
            a=noise((1,16,7),torch.float32,1)
            scheduler=build_action_flow_match_inference_scheduler(training_config=self.cfg.training,inference_config=self.cfg.inference)
            assert len(scheduler.timesteps)==20
            for t in scheduler.timesteps:
                a=scheduler.step(self.action(a,t.to(self.device).expand(1,16),c.state,kv,ac),t,a)
        return a[0].float().cpu().numpy(),torch.cat((anchor,z),2),kv


@dataclass(frozen=True)
class Evidence:
    """Observer output. Source must be disclosed by evaluation, e.g. 'oracle-physical'."""
    is_empty: bool
    held_object: str | None
    arrived_spatially: bool
    inside_strict_spatial_region: bool
    passed_goal_region: bool
    grasp_complete: bool = False
    release_complete: bool = False
    placement_verified: bool = False
    explicit_failure: str | None = None
    handoff_ready: bool = False
    fixture_result_verified: bool = False


class Completion:
    def __init__(self, operation, stable_controls, *, evidence_source):
        if operation.mode_valid is False or stable_controls<2 or not evidence_source:
            raise ValueError('need explicit valid observer policy and inertia/hold budget')
        self.op,self.stable=operation,stable_controls
        self.source=evidence_source
        self.count=0
        self.consecutive=0
        self.first_arrival=None
        self.stable_arrival=None
        self.overshoot=False
        self.handoff_success=False

    def update(self, evidence):
        self.count+=1
        if evidence.explicit_failure:
            return 'failure:'+evidence.explicit_failure
        held=evidence.held_object==self.op.object_id
        if self.op.completion_kind == 'fixture_result':
            state_ok = (evidence.grasp_complete if self.op.mode == 'GRASP' else
                        evidence.release_complete and not held if self.op.mode == 'RELEASE' else
                        evidence.is_empty if self.op.mode == 'MOVE_OPEN' else True)
            arrival=complete=bool(state_ok and evidence.fixture_result_verified)
        elif self.op.mode in ('MOVE_OPEN','MOVE_CLOSED'):
            right_state=evidence.is_empty if self.op.mode=='MOVE_OPEN' else held
            arrival=bool(right_state and evidence.arrived_spatially)
            complete=bool(arrival and evidence.inside_strict_spatial_region)
            self.overshoot |= bool((self.first_arrival is not None or evidence.passed_goal_region)
                                   and not evidence.inside_strict_spatial_region)
        elif self.op.mode=='GRASP':
            arrival=complete=bool(held and evidence.grasp_complete)
        else:
            destination=self.op.completion_kind=='detachment' or evidence.placement_verified
            arrival=complete=bool(not held and evidence.is_empty and evidence.release_complete and destination)
        if arrival and self.first_arrival is None:
            self.first_arrival=self.count
        self.consecutive=self.consecutive+1 if complete else 0
        if self.consecutive>=self.stable and self.stable_arrival is None:
            self.stable_arrival=self.count
        self.handoff_success |= self.stable_arrival is not None and complete and evidence.handoff_ready
        return 'complete' if self.stable_arrival is not None and complete else None


def execute_chunk(live_step:Callable, adapter:ResyncObservationAdapter, op, commands, *,
                  completion=None, observer=None, protocol='RH16', record=None):
    if protocol not in ('RH16','oracle_event_stop','observer_event_stop') or np.shape(commands)!=(16,7):
        raise ValueError('invalid protocol or action horizon')
    stop=protocol!='RH16'
    if (completion is None)!=(observer is None) or (stop and observer is None):
        raise ValueError('event stop requires a separate explicit observer and completion evidence')
    if protocol=='observer_event_stop' and 'oracle' in completion.source.lower():
        raise ValueError('oracle completion must be reported under the oracle protocol')
    evidence_status=None
    for i,predicted in enumerate(commands,1):
        command=np.clip(predicted,-1,1)
        observation_before_sync,done=live_step(command)
        obs,boundary=adapter.capture(op.object_id)
        if observer is not None:
            evidence_status=completion.update(observer(command,obs,boundary))
        if record is not None:
            record(i,predicted,command,obs,boundary,evidence_status)
        if done or evidence_status and stop:
            return i,obs,evidence_status if evidence_status else 'native_done'
    return 16,obs,evidence_status
