"""Versioned V2-Event input and loss contracts. No training driver."""
from dataclasses import dataclass

import h5py
import numpy as np
import torch
from wan_v2_spatial import features_for_spatial_samples, path_features, region_masks, video_fm
from wan_v2_train_geometry import pad_positions, xml_camera

MIN_UV, MAX_UV = -32., 159.
HORIZON = 16
LENGTHS = (4, 8, 12, 16)
RESYNC_OBSERVATION = 'canonical-resync-expert-post-forward-v1'


def in_bounds(uv, lo=MIN_UV, hi=MAX_UV):
    uv = np.asarray(uv)
    return np.isfinite(uv).all(-1) & ((uv >= lo) & (uv <= hi)).all(-1)


def project_expanded(xyz, pos, rotation, fovy):
    local = (xyz - pos) @ (rotation * [1, -1, -1])
    depth = local[..., 2]
    valid = np.isfinite(local).all(-1) & (depth > 0)
    uv = np.divide(local[..., :2], depth[..., None], where=valid[..., None],
                   out=np.full(local[..., :2].shape, np.nan))
    uv = 63.5 + 64 / np.tan(np.deg2rad(fovy) / 2) * uv
    return uv, valid & in_bounds(uv)


def condition_path(uv, *, spatial_samples=False):
    uv = np.asarray(uv)
    if not len(uv) or not in_bounds(uv).all():
        raise ValueError('V2-Event path must be finite in [-32,159]')
    return features_for_spatial_samples(uv) if spatial_samples else path_features(uv)


def augmented_path(path, seed, max_px, blocked):
    """Boundary-aware smooth perturbation, conservative zero fallback."""
    feat = condition_path(path, spatial_samples=True)
    xy = np.asarray(path, dtype=np.float64)
    s = feat[:, 2]
    if not max_px or not s[-1]:
        return feat
    clearance = np.minimum(xy-MIN_UV, MAX_UV-xy).min(axis=-1)
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 2 * np.pi, size=2)
    d, e = np.array([np.cos(a), np.sin(a)]), np.array([np.cos(b), np.sin(b)])
    offset = np.sin(np.pi*s[:, None])**2 * (d + .5*np.cos(np.pi*s[:, None])*e)
    offset *= max_px / max(np.linalg.norm(offset, axis=1).max(), 1e-12)
    offset *= np.minimum(1., clearance/max_px)[:, None] * .9
    base = np.diff(xy, axis=0)
    turns = np.flatnonzero(np.sum(feat[1:, 3:5]*feat[:-1, 3:5], axis=-1) < .85)
    for k in turns:
        offset *= np.minimum(1., np.abs(np.arange(32)-k)/3.)[:, None]
    proposed = xy + offset
    changed = np.diff(proposed, axis=0)
    if not in_bounds(proposed).all() or (np.sum(base*changed, axis=-1) < 0).any():
        return feat

    def hits(points):
        coords = np.concatenate([np.linspace(a, b, int(np.ceil(np.linalg.norm(b-a)*2))+1)
                                 for a,b in zip(points[:-1], points[1:], strict=True)])
        valid = in_bounds(coords, 0, 127)
        x, y = coords[valid].round().astype(int).T
        return set(zip(x[blocked[y, x]], y[blocked[y, x]]))

    def crosses(points):
        a, b = points[:-1], points[1:]
        ab = b - a
        cross1 = np.cross(ab[:, None], a[None] - a[:, None])
        cross2 = np.cross(ab[:, None], b[None] - a[:, None])
        return np.triu((cross1*cross2 < 0) & (cross1.T*cross2.T < 0), 2)

    if hits(proposed) - hits(xy) or (crosses(proposed) & ~crosses(xy)).any():
        return feat
    return condition_path(proposed)


@dataclass(frozen=True)
class Supervision:
    """GT prefixes only. Length and masks stay outside both model inputs."""
    video: torch.Tensor
    action: torch.Tensor
    video_valid: torch.Tensor
    action_valid: torch.Tensor
    moving: torch.Tensor
    near: torch.Tensor


def load_window(row, operation, t, length, *, include_path=True):
    """Read only the current anchor and the real part of this operation's future."""
    if length not in LENGTHS or not operation['start'] <= t < t+length <= operation['end']:
        raise ValueError('window crosses operation boundary')
    view_names = ('agentview_rgb', 'eye_in_hand_rgb')
    frames = slice(t,t+length+1)
    with h5py.File(row['path'],'r') as f:
        resynced = row.get('observation_contract') == RESYNC_OBSERVATION
        if resynced:
            import json
            if json.loads(f.attrs['provenance']).get('observation_contract') != RESYNC_OBSERVATION:
                raise ValueError('Resync index does not point to a synchronized observation archive')
        q = f['proprio'][t]
        action = f['actions'][t:t+length]
        assert np.isfinite(action).all() and action.shape==(length,7)
        j = None if operation['object'] is None else list(f['names'].asstr()[:]).index(operation['object'])
        arm=np.unpackbits(f['mask_bits'][frames,0],axis=-1,count=128).astype(bool)
        obj=np.zeros_like(arm) if j is None else np.unpackbits(f['mask_bits'][frames,j+1],axis=-1,count=128).astype(bool)
        if row['source']=='expert' and not resynced:
            assert f['frame_ok'][frames].all()
            with h5py.File(row['raw'],'r') as original:
                demo=original[f"data/demo_{row['episode']}"]
                assert np.array_equal(action,demo['actions'][t+1:t+length+1])
                views=tuple(np.ascontiguousarray(demo['obs'][name][frames][:,::-1]) for name in view_names)
                cam=xml_camera(demo.attrs['model_file'])
        else:
            assert np.array_equal(f['frame_index'][frames],np.arange(t,t+length+1))
            if resynced:
                assert f['frame_ok'][frames].all()
                assert np.array_equal(f['archive_state_index'][frames],np.arange(t+1,t+length+2))
                assert np.array_equal(f['archive_action_index'][t:t+length],np.arange(t+1,t+length+1))
            views=tuple(f[name][frames] for name in view_names)
            cam=f['camera_position'][t,0],f['camera_rotation'][t,0],f['camera_fovy'][0]
    keypoints,valid=project_expanded(pad_positions(q),*cam)
    feat=condition_path(operation['path'],spatial_samples=True) if include_path else None
    condition=(feat,obj[0,None],np.array([operation['terminal']=='OPEN',operation['terminal']=='CLOSE']),
               q,keypoints,valid)
    return views,condition,action,arm,obj


def materialize(video_prefix, action_prefix, arm, obj):
    length = action_prefix.shape[1]
    if length not in LENGTHS or action_prefix.shape[2:] != (7,):
        raise ValueError('expected 4/8/12/16 real action steps')
    if video_prefix.shape[1:] != (48, 1+length//4, 8, 16):
        raise ValueError('expected anchor plus one latent per four real frames')
    if not (arm.shape == obj.shape == (len(action_prefix), length+1, 128, 128)):
        raise ValueError('expected masks only through the same real observation')
    if length == HORIZON:
        moving, near = region_masks(arm, obj)
    else:
        pad = (0, 0, 0, 0, 0, HORIZON-length)
        moving, near = region_masks(torch.nn.functional.pad(arm, pad), torch.nn.functional.pad(obj, pad))
    av = torch.arange(16, device=action_prefix.device)[None] < length
    vv = torch.arange(4, device=video_prefix.device)[None, :, None, None] < length//4
    action = torch.nn.functional.pad(action_prefix, (0, 0, 0, HORIZON-length))
    video = torch.nn.functional.pad(video_prefix[:, :, 1:], (0, 0, 0, 0, 0, 4-length//4))
    return Supervision(video, action, vv.expand(len(video), -1, -1, -1),
                       av.expand(len(action), -1), moving & vv, near & vv)


def flow_inputs(clean, noise, sigma, valid):
    sigma = sigma.to(dtype=clean.dtype)
    noisy = (1-sigma)*clean + sigma*noise
    return torch.where(valid, noisy, noise), torch.where(valid, noise-clean, 0.)


def video_loss(flow, target, weight, supervision):
    return video_fm(flow, target, weight, supervision.moving, supervision.near, supervision.video_valid)


def action_loss(flow, target, timesteps, scheduler, supervision):
    from open_wam.models.common.flow_supervision import reduce_slot_aligned_action_flow_match_loss
    valid = supervision.action_valid
    if not bool(valid.all()):
        flow, target, timesteps = flow[valid][None], target[valid][None], timesteps[valid][None]
    return reduce_slot_aligned_action_flow_match_loss(flow_pred=flow, targets=target, timesteps=timesteps,
                                                       scheduler=scheduler, action_mask=None)


def confirmed_prefix(actions, step, observer):
    """Offline/mock execution contract. Observer decides goal/interaction, not grip equality."""
    for i, action in enumerate(actions, 1):
        observation = step(action)
        if observer(observation):
            return i, True
    return len(actions), False
