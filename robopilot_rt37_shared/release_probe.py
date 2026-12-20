"""Final mixed-batch check on the corrected release. No parameter update."""
from .reader import D,episodes
from .data import TrainingRows,WindowSampler
from .text import RoboTwinTraining
from robopilot.foundation import load_native
from robopilot.preencode import encode_video
from common import save
from collections import Counter
import time,torch,numpy as np,yaml,random,json
def main():
    torch.cuda.set_per_process_memory_fraction(.79)
    cfg=yaml.safe_load((D.parent/'robopilot/sep_v37.yaml').read_text())
    torch.manual_seed(350);random.seed(350)
    ds=TrainingRows(preencoded=False)
    sampler=WindowSampler(ds,cfg['sampling'],0,16,128,350)
    ix=list(sampler)[:128]
    info=ds.table.take(ix)
    print('coverage',len(set(info['task_name'].to_pylist())),Counter(info['quality'].to_pylist()),flush=True)
    xs=[ds[i] for i in ix]
    native=load_native(cfg['foundation']+'/checkpoint_step_154000.safetensors')
    model=RoboTwinTraining(native,**cfg['model']).train()
    counts=Counter()
    for name,p in model.named_parameters():
        key=name.split('.')[0] if not name.startswith('native.') else '.'.join(name.split('.')[1:3])
        counts[('trained/' if p.requires_grad else 'frozen/')+key]+=p.numel()
    print(counts,flush=True)
    with torch.no_grad():
        for k in range(0,len(xs),4):
            block=xs[k:k+4]
            px=torch.from_numpy(np.stack([np.stack(s.pop('video')) for s in block]))
            video=(px.to('cuda',dtype=torch.bfloat16)*(2/255)-1).permute(0,4,1,2,3).contiguous()
            values=encode_video(video,vae=native.video_backbone.vae).to(torch.bfloat16).cpu()
            for s,v in zip(block,values):
                s.pop('first_frame_image')
                s['vae_latent']=v
    del px,video,values
    torch.cuda.empty_cache()
    results=[]
    for b in [64,96,128]:
        if b>64 and results[-1]['peak_gib']>64:break
        torch.cuda.reset_peak_memory_stats()
        try:
            for rep in range(2):
                torch.cuda.synchronize()
                t=time.perf_counter()
                batch=xs[:b]
                out=model(batch)
                out['loss'].backward()
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-t
                assert all(v.isfinite().all() for v in out.values())
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                assert model.injector.projections[0].weight.grad.float().norm().item()>0
                model.zero_grad(set_to_none=True)
            a=dict(batch=b,device=torch.cuda.get_device_name(),prefix_exact=model.prefix_mode,seconds=elapsed,rows_s=b/elapsed,
                   loss={k:v.item() for k,v in out.items()},peak_gib=torch.cuda.max_memory_allocated()/2**30,
                   reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                   objects=int(info.slice(0,b)['left_reference_present'].to_numpy().sum()+info.slice(0,b)['right_reference_present'].to_numpy().sum()))
            print(a,flush=True)
            results.append(a)
            save(D/'reports/release_probe.json',dict(tasks=len(set(info['task_name'].to_pylist())),
                 samples=len(xs),qualities=Counter(info['quality'].to_pylist()),counts=counts,results=results))
        except torch.cuda.OutOfMemoryError:
            print('OOM',b,flush=True)
            break
    assert results
if __name__=='__main__':main()
