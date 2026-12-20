"""Check the upstream umT5 fast path on this H20 before opting in."""
from .reader import D
import os,json,time,random
from pathlib import Path
import yaml
import torch
from robopilot.foundation import load_native
from openwam.dataloader.transforms.multiview import format_prompt_for_inference
from openwam.model.video_backbone.wan.encode import encode_text, TrainTextEmbedCache
@torch.no_grad()
def main():
    cfg=yaml.safe_load((D.parent/'robopilot/sep_v37.yaml').read_text())
    model=load_native(Path(cfg['foundation'])/'checkpoint_step_154000.safetensors')
    bb=model.video_backbone
    kw=dict(tokenizer=bb._tokenizer,text_encoder=bb.text_encoder,device=bb.device)
    os.environ['OPENWAM_TEXT_MISS_FAST']='1'
    rng=random.Random(350)
    seen=sorted(set(format_prompt_for_inference(x) for f in (D/'states').glob('*.json') for x in json.loads(f.read_text())))
    print(len(seen),flush=True)
    reports=[]
    for k in range(6):
        xs=rng.sample(seen,64)
        if k==5:xs=sorted(seen,key=len)[-64:]
        torch.cuda.synchronize()
        t=time.perf_counter()
        native,lens=encode_text(xs,**kw)
        torch.cuda.synchronize()
        t1=time.perf_counter()
        fast,l=encode_text(xs,**kw,cache=TrainTextEmbedCache(0))
        torch.cuda.synchronize()
        t2=time.perf_counter()
        assert torch.equal(l,lens)
        vary=encode_text(xs[::-1],**kw)[0].flip(0)
        def err(a,b):
            dif=(a-b).float()
            return dict(max=dif.abs().amax().item(),mean=dif.abs().mean().item(),rel=(dif.norm()/a.float().norm()).item(),exact=torch.equal(a,b))
        rep=dict(native_s=t1-t,optimized_s=t2-t1,length=int(l.max()),fast=err(native,fast),native_reverse=err(native,vary))
        reports.append(rep)
        print(rep,flush=True)
    (D/'reports/text_probe.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
