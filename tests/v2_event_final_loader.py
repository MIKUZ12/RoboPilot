"""Candidate-only batch materialization for mixed valid lengths. No training loop."""
from collections import defaultdict

import numpy as np
import torch

from wan_v2_event_contract import Supervision, load_window, materialize
from wan_v2_network import encode
from wan_v2_spatial import Intent


def materialize_candidates(pipe, camera_names, selections, device):
    """Use one causal VAE per valid-length group, then pack identical 16-step shapes."""
    groups=defaultdict(list)
    for i,(episode,operation,t,length) in enumerate(selections):
        read=load_window(episode,operation,t,length)
        groups[length].append((i,read))
    packed=[]
    for length,group in groups.items():
        indices,reads=zip(*group,strict=True)
        views,conditions,act,arm,obj=zip(*reads,strict=True)
        rgb={name:torch.from_numpy(np.stack([v[j] for v in views])) for j,name in enumerate(camera_names)}
        with torch.no_grad():
            z=encode(pipe,rgb,device)
        def tensor(values,dtype=None):
            return torch.as_tensor(np.stack(values),device=device,dtype=dtype)
        condition=Intent(*(tensor(v,torch.float32) for v in zip(*conditions,strict=True)))
        sup=materialize(z,tensor(act,torch.float32),tensor(arm),tensor(obj))
        packed.append((indices,condition,z[:,:,:1],sup))
    order=torch.as_tensor(np.argsort([i for ids,*_ in packed for i in ids]),device=device)
    def regroup(index,cls):
        return cls(*(torch.cat([getattr(row[index],k) for row in packed],0)[order] for k in cls.__dataclass_fields__))
    return (regroup(1,Intent),torch.cat([p[2] for p in packed],0)[order],
            regroup(3,Supervision))
