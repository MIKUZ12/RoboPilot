"""Real full/short Train batch preparation for V2.1 PATH and SUBTASK."""
from collections import defaultdict
from dataclasses import fields

import numpy as np
import torch
from torch import distributed as dist

from open_wam.models.common.flow_training import build_frame_aligned_action_flow_match_train_artifacts
from train_wan_v2_spatial import video_artifact
from wan_v21_model import ComposableIntent, RoutedIntent, encode_subtasks
from wan_v2_event_contract import Supervision, materialize
from wan_v2_network import encode


def build_intent(samples,asset,device):
    c = [x["condition"] for x in samples]
    def stack(key,dtype=torch.float32):
        return torch.as_tensor(np.stack([x[key] for x in c]),device=device,dtype=dtype)
    coords = [x["path"] for x in c if x["intent_type"] == "PATH"]
    text = [x["subtask"] for x in c if x["intent_type"] == "SUBTASK"]
    path = torch.as_tensor(np.stack(coords),device=device) if coords else torch.empty((0,32,6),device=device)
    ids = torch.as_tensor([x["mode_id"] if x["mode_valid"] else 0 for x in c],device=device,dtype=torch.long)
    base = (path.float(),stack("object_mask"),stack("terminal_grip"),stack("proprio"),
            stack("current_geometry"),stack("geometry_valid"),ids,stack("mode_valid",torch.bool))
    if text:
        tokens,valid = encode_subtasks(asset,text,device)
        intent = RoutedIntent(*base,torch.tensor([x["intent_type"] == "SUBTASK" for x in c],device=device),tokens,valid)
    else:
        intent = ComposableIntent(*base)
    intent.validate()
    return intent


@torch.no_grad()
def encode_batch(samples, cfg, pipe, device):
    """Encode each real prefix independently of the absent suffix, then pad in latent/action space."""
    def views(items, anchor_only=False):
        n = 1 if anchor_only else None
        return {name:torch.from_numpy(np.stack([x["views"][i][:n] for x in items]))
                for i,name in enumerate(cfg.data.camera_names)}
    anchor = encode(pipe,views(samples,True),device)
    by_length = defaultdict(list)
    for index,x in enumerate(samples):
        by_length[x["valid_length"]].append(index)
    result = {}
    evidence = {}
    for n,indices in by_length.items():
        batch = [samples[i] for i in indices]
        latent = encode(pipe,views(batch),device)
        actions = torch.as_tensor(np.stack([x["action"] for x in batch]),device=device,dtype=torch.float32)
        masks = [torch.as_tensor(np.stack([x[key] for x in batch]),device=device,dtype=torch.bool)
                 for key in ("arm_masks","object_masks")]
        prefix = materialize(latent,actions,*masks)
        for j,i in enumerate(indices):
            result[i] = Supervision(*(getattr(prefix,field.name)[j] for field in fields(Supervision)))
        evidence[n] = dict(encoded_frames=n+1,latent_frames=latent.shape[2])
    combined = Supervision(*(torch.stack([getattr(result[i],f.name) for i in range(len(samples))])
                             for f in fields(Supervision)))
    return anchor,combined,evidence


def make_video_fm(supervision,cfg):
    valid = supervision.video_valid[:,None]
    clean = torch.where(valid,supervision.video,0.)
    s,t,noisy,target = video_artifact(clean,cfg.training)
    # With clean=0 at absent locations, the native FM target is exactly the sampled noise.
    noise = target
    return (t,torch.where(valid,noisy,noise),torch.where(valid,target,0.),
            s.training_weight(t.flatten()).reshape(len(noisy),4))


def make_action_fm(supervision,cfg):
    valid = supervision.action_valid[...,None]
    clean = torch.where(valid,supervision.action,0.)
    art = build_frame_aligned_action_flow_match_train_artifacts(clean,None,training_config=cfg.training,
                                                                  num_frames=4,action_per_frame=4)
    return art,torch.where(valid,art.noisy_actions,art.targets),torch.where(valid,art.targets,0.)


def global_loss(local_loss, local_count, group=None):
    """Restore a true global valid-slot mean before distributed gradient averaging."""
    if not dist.is_initialized():
        return local_loss
    total = local_count.detach().to(device=local_loss.device,dtype=torch.float32).clone()
    dist.all_reduce(total, group=group)
    return local_loss * (dist.get_world_size(group) * local_count / total)
