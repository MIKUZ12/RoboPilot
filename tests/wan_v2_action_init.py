"""Head-preserving initialization and sequential unit-Gaussian activation audit."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from open_wam.models.action_decoders.video_conditioned_expert import ConditionedActionTransformerBlock
from wan_v1_network import PRE, attention_block


def interpolate_weight(src, shape, key):
    original=tuple(src.shape)
    # Native action modulation removes a leading singleton in some OpenWAM versions.
    if src.ndim==len(shape)+1 and src.shape[0]==1:
        src=src.squeeze(0)
    if src.ndim!=len(shape):raise ValueError((key,original,shape))
    axes=[i for i,(a,b) in enumerate(zip(src.shape,shape,strict=True)) if a!=b]
    linear=key.endswith('.weight') and src.ndim==2
    if linear and any(tag in key for tag in ('.to_q.','.to_k.','.to_v.')):
        assert src.shape[0]==shape[0]==3072 and set(axes)<={1}
    if linear and '.to_out.' in key:
        assert src.shape[1]==shape[1]==3072 and set(axes)<={0}
    alpha=math.sqrt(src.shape[1]/shape[1]) if linear and shape[1]<src.shape[1] else 1.
    x=src.float()
    for axis in axes:
        moved=x.movedim(axis,-1)
        converted=F.interpolate(moved.reshape(-1,1,moved.shape[-1]),size=shape[axis],
                                mode='linear',align_corners=True)
        x=converted.reshape(*moved.shape[:-1],shape[axis]).movedim(-1,axis)
    return x*alpha,dict(source_shape=original,target_shape=list(shape),axes=axes,alpha=alpha)


@torch.no_grad()
def initialize(block,source,idx,measure=False):
    prefix=f'visual_tower.core.blocks.{idx}.'
    src={k.removeprefix(prefix):v for k,v in source.items() if k.startswith(prefix)}
    params=dict(block.named_parameters())
    assert params.keys()==src.keys(),(params.keys()-src.keys(),src.keys()-params.keys())
    report={}
    for k,dst in params.items():
        w=src[k].to(dst.device)
        val,record=interpolate_weight(w,tuple(dst.shape),k)
        dst.copy_(val)
        if measure and k.endswith('.weight') and val.ndim==2:
            # Empirical RMS of the output to standard normal probes, before bias.
            outputs=[]
            for matrix in (w,val):
                x=torch.randn(32,matrix.shape[1],device=w.device,dtype=torch.float32)
                outputs.append(float(F.linear(x,matrix.float()).std()))
            record['gaussian_output_std']=outputs
        report[k]=dict(**record,numel=dst.numel())
    return report


@torch.no_grad()
def audit(out):
    torch.manual_seed(173);device=torch.device('cuda')
    source=torch.load(PRE/'model_state.pt',weights_only=True,map_location='cpu',mmap=True)['model_state_dict']
    h=torch.randn(1,16,2048,device=device,dtype=torch.bfloat16)
    # Unit-variance state input, fixed native-shaped action modulation, context and visual keys.
    temb=torch.zeros(1,16,6,2048,device=device,dtype=torch.bfloat16)
    ctx=torch.randn(1,16,2048,device=device,dtype=torch.bfloat16)
    results=[];mapping={}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(30):
            block=ConditionedActionTransformerBlock(dim=2048,ffn_dim=8192,num_heads=24,attention_head_dim=128,
                      cross_attn_norm=True,eps=1e-6).to(device=device,dtype=torch.bfloat16).eval()
            mapping[i]=initialize(block,source,i,True)
            kv=tuple(torch.randn(1,24,160,128,device=device,dtype=torch.bfloat16) for _ in range(2))
            h,_,_=attention_block(block,h,temb,None,ctx,visual_kv=kv)
            results.append(dict(layer=i,mean=float(h.float().mean()),std=float(h.float().std()),finite=bool(torch.isfinite(h).all())))
            del block
    (out/'action_mapping.json').write_text(json.dumps(mapping))
    (out/'action_activation.json').write_text(json.dumps(results,indent=2))
    print(results,flush=True)
    assert all(r['finite'] and .01<r['std']<100 and abs(r['mean'])<100 for r in results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);audit(p.parse_args().out)
