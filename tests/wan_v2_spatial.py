"""V2 operation intent and view-local residuals; 32 spatial samples have no time labels."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def path_features(points):
    p=np.asarray(points,np.float64)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():
        raise ValueError('expected nonempty finite pixel polyline [N,2]')
    p=p[np.r_[True,np.any(p[1:]!=p[:-1],axis=1)]]
    if len(p)==1:
        uv=np.repeat(p,32,axis=0)
    else:
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        uv=np.stack([np.interp(np.linspace(0,1,32)*d[-1],d,c) for c in p.T],axis=1)
    return features_for_spatial_samples(uv)


def features_for_spatial_samples(points):
    """Encode an already arc-resampled 32-point path without a second resampling."""
    uv=np.asarray(points,np.float64)
    if uv.shape!=(32,2) or not np.isfinite(uv).all():
        raise ValueError('expected 32 finite arc samples')
    s=np.linspace(0,1,32)
    if np.all(uv==uv[0]):s[:]=0
    tangent=np.gradient(uv,axis=0)
    tangent/=np.maximum(1e-12,np.linalg.norm(tangent,axis=1,keepdims=True))
    return np.column_stack((uv/127,s,tangent,np.arange(32)==31)).astype(np.float32)


def mlp(n):
    return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128))


def zero_proj():
    p=nn.Linear(128,3072)
    nn.init.zeros_(p.weight);nn.init.zeros_(p.bias)
    return p


@dataclass
class Intent:
    path: torch.Tensor
    mask: torch.Tensor
    grip: torch.Tensor
    state: torch.Tensor
    keypoints: torch.Tensor
    valid: torch.Tensor


class IntentLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(3072)
        self.q=nn.Linear(3072,128)
        self.k=nn.Linear(128,128)
        self.v=nn.Linear(128,128)
        self.view=nn.Parameter(torch.empty(1,128))
        self.time=nn.Parameter(torch.empty(4,128))
        self.y=nn.Parameter(torch.empty(4,128))
        self.x=nn.Parameter(torch.empty(4,128))
        for p in (self.view,self.time,self.y,self.x):
            nn.init.normal_(p,std=.02)
        self.path=zero_proj();self.obj=zero_proj();self.grip=zero_proj();self.state=zero_proj()

    def forward(self,h,encoded,key_mask=None):
        tokens,obj,grip,state=encoded
        b=h.shape[0]
        if h.shape[1:]!=(160,3072):
            raise ValueError('expected local cold-start 5x4x8 layout')
        ext=h[:,32:].reshape(b,4,4,8,3072)[:,:,:,:4]
        pos=self.view+self.time[:,None,None]+self.y[None,:,None]+self.x[None,None,:]
        query=(self.q(self.norm(ext))+pos).reshape(b,64,128)
        def heads(t):
            return t.reshape(b,-1,4,32).transpose(1,2)
        values=F.scaled_dot_product_attention(heads(query),heads(self.k(tokens)),heads(self.v(tokens)),attn_mask=key_mask)
        delta=self.path(values.transpose(1,2).reshape(b,4,4,4,128))
        shared=self.state(state)[:,None,None,None]
        external=delta+self.obj(obj)[:,None]+shared
        wrist=(self.grip(grip)[:,None,None,None]+shared).expand_as(external)
        future=torch.cat((external,wrist),dim=3).reshape(b,128,3072).to(h)
        return torch.cat((h[:,:32],h[:,32:]+future),dim=1)


class SpatialIntent(nn.Module):
    def __init__(self,mean,std):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32).reshape(8))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32).reshape(8).clamp_min(1e-6))
        self.coord=mlp(6);self.geometry=mlp(6)
        self.type_emb=nn.Embedding(2,128)
        self.obj=nn.Sequential(nn.Conv2d(1,128,3,stride=2,padding=1),nn.SiLU())
        self.grip=mlp(2);self.state=mlp(8)
        self.layers=nn.ModuleList(IntentLayer() for _ in range(15))

    def forward(self,c):
        keypoints=torch.where(c.valid[...,None].bool(),c.keypoints/127,0.)
        geometry=self.geometry(torch.cat((keypoints.flatten(1),c.valid.float()),dim=1))
        tokens=torch.cat((self.coord(c.path)+self.type_emb.weight[0],
                          (geometry+self.type_emb.weight[1])[:,None]),dim=1)
        mask=F.avg_pool2d(c.mask.float(),16)
        obj=self.obj(mask).permute(0,2,3,1)*(mask.sum((1,2,3))>0)[:,None,None,None]
        return tokens,obj,self.grip(c.grip),self.state((c.state-self.mean)/self.std)


def sigma_nodes():
    u=np.r_[1.,.65,np.linspace(.30,0,19)]
    return u,5*u/(1+4*u)


@torch.no_grad()
def sample_video(forward,noise,*,prefix_only=False):
    _,sigmas=sigma_nodes()
    z=noise
    for i,(current,nxt) in enumerate(zip(sigmas[:-1],sigmas[1:],strict=True)):
        t=torch.full((len(z),4),current*1000.,device=z.device,dtype=torch.float32)
        v,kv=forward(z,t,capture=i==2)
        if i==2:
            cached=tuple((k.detach(),val.detach()) for k,val in kv)
            if len(cached)!=30:raise ValueError('expected 30 layers of video K/V')
            if prefix_only:return z,cached
        z=(z.float()+(nxt-current)*v.float()).to(noise.dtype)
    return z,cached


def region_masks(arm,obj):
    """Boolean current+future masks, B x 17 x H x W; never part of the model inputs."""
    if arm.shape!=obj.shape or arm.shape[1:]!=(17,128,128):
        raise ValueError('expected paired 17-frame masks')
    b=len(arm)
    def inflate(x):
        return F.max_pool2d(x.float().reshape(-1,1,128,128),7,1,3).reshape(x.shape).bool()
    def pool(x):
        return F.max_pool2d(x.float().reshape(-1,1,128,128),16,16).reshape(b,4,8,8).bool()
    def union(x):
        return x.reshape(b,4,4,128,128).any(2)
    moving=pool(inflate(union((arm[:,1:]^arm[:,:-1])|(obj[:,1:]^obj[:,:-1]))))
    near=pool(union(inflate(arm[:,1:])&inflate(obj[:,1:])))
    return moving,near


def video_fm(pred,target,time_weight,moving,near,valid):
    if pred.shape!=target.shape or pred.shape[1:]!=(48,4,8,16):
        raise ValueError('future video shape mismatch')
    ext=torch.where(near,3.,torch.where(moving,2.,1.))
    raw=torch.cat((ext,torch.full_like(ext,1.5)),dim=-1)
    valid=valid.expand_as(raw).bool()
    n=valid.sum((1,2,3))
    if (n==0).any():raise ValueError('no valid future')
    raw=torch.where(valid,raw,0.)
    weights=raw*n[:,None,None,None]/raw.sum((1,2,3))[:,None,None,None]
    err=(pred.float()-target.float()).square().mean(1)*time_weight.reshape(-1,4,1,1)
    loss=(weights*valid*err).sum()/valid.sum()
    def stat(mask):
        mask=valid&mask
        return ((err.detach()*mask).sum(),mask.sum())
    blank=torch.zeros_like(near)
    stats=dict(native=stat(valid),motion=stat(torch.cat((moving,blank),-1)),
               interaction=stat(torch.cat((near,blank),-1)),wrist=stat(torch.cat((blank,~blank),-1)),
               weight_sum=(weights*valid).sum().detach(),valid_count=valid.sum())
    return loss,stats
