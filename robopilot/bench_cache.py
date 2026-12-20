"""Real V3.7 B4 forward/backward timing, no optimizer step or training checkpoint."""
import json, time, statistics, yaml
from pathlib import Path
from collections import Counter
import torch
from .train import as_list
from dataset37 import RefinedDataset
from torch.utils.data import DataLoader

def main():
    from .foundation import load_native
    from .model import RoboPilot
    cfg=yaml.safe_load(Path(__file__).with_name('sep_v37.yaml').read_text())
    native=load_native(Path(cfg['foundation'])/'checkpoint_step_154000.safetensors')
    m=RoboPilot(native,**cfg['model']).train()
    sizes=Counter()
    for k,p in m.named_parameters():
        name=k.split('.')[0] if not k.startswith('native.') else '.'.join(k.split('.')[1:3])
        sizes[(name,p.requires_grad)]+=p.numel()
        assert 'lora' not in k.lower()
    print('parameters',sum(p.numel() for p in m.parameters() if p.requires_grad),sizes.most_common(12),flush=True)
    ds=[RefinedDataset(preencoded=c) for c in (False,True)]
    uids=[task+'__episode_0000000' for task in ('fill_pen_holder','deposit_coin','cover_blocks','fold_clothes')]
    ix=ds[0].table.select(['episode_uid']).to_pandas().groupby('episode_uid').indices
    batches=[[int(ix[u][t%len(ix[u])]) for u in uids] for t in [0, -1,-13,90,181,228,260,47,120,85,98,144,61,48,75,92]]
    # Use all batch positions for each real clip. The B4 BF16 kernels can
    # round differently at another position. Compare like for like, including tails.
    from openwam.model.video_backbone.wan.encode import encode_video,preprocess_video
    for indices in batches[:4]:
        rows=[ds[0][i] for i in indices]
        online=torch.cat([preprocess_video(row["video"],dtype=torch.bfloat16,device="cuda") for row in rows])
        encs=torch.stack([encode_video(online.roll(j,0),vae=native.video_backbone.vae).roll(-j,0) for j in range(4)])
        targets=torch.stack([ds[1][i]["vae_latent"] for i in indices]).cuda()
        pos=torch.tensor([(ds[0].table["t"][i].as_py()-j)%4 for j,i in enumerate(indices)])
        matched=encs[pos,torch.arange(4)]
        print('matched, arbitrary, natural reorder max; mean', (matched-targets).abs().max().item(),
              (encs[0]-targets).abs().max().item(),(encs[0]-encs[2]).abs().max().item(),
              (encs[0]-targets).float().abs().mean().item(),flush=True)
        assert torch.equal(matched,targets)
    batches=[[int(ix[u][(t+j)%len(ix[u])]) for j,u in enumerate(uids)]
             for t in range(0, 16*8, 8)]
    for indices in batches[:4]:
        x,y=[m.prepare([d[i] for i in indices]) for d in ds]
        for a,b in zip(x,y):
            for k,v in a.items():
                if torch.is_tensor(v):
                    if not torch.equal(v,b[k]):
                        print('mismatch',k,(v.float()-b[k].float()).abs().max().item(),flush=True)
                        raise AssertionError(k)
                else:assert v==b[k],k
    print('all inputs equal, including masks, first frame, text, padded tails and SEP',flush=True)
    # Prime two iterators before the timed segments, using the identical index sequence.
    loaders=[iter(DataLoader(d,batch_sampler=batches,num_workers=2,collate_fn=as_list,
                             multiprocessing_context='spawn')) for d in ds]
    runs=[[],[]];losses={}
    for j in range(len(batches)):
        for i in ([0,1] if j%2==0 else [1,0]):
            torch.manual_seed(711+j)
            m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
            samples=next(loaders[i])
            ready=time.perf_counter()
            b=m.prepare(samples)
            torch.cuda.synchronize()
            prepared=time.perf_counter()
            result=m.compute_loss(*b)
            result['loss'].backward()
            torch.cuda.synchronize()
            end=time.perf_counter()
            metrics=[v.item() for v in result.values()]
            assert torch.isfinite(result['loss'])
            if j in losses:torch.testing.assert_close(metrics,losses[j],atol=1e-5,rtol=1e-4)
            losses[j]=metrics
            if j>=4:runs[i].append([ready-start,prepared-ready,end-prepared,end-start])
            print(j,i,round(end-start,4),metrics[0],flush=True)
    means=[[statistics.mean(a) for a in zip(*r)] for r in runs]
    medians=[[statistics.median(a) for a in zip(*r)] for r in runs]
    speed=means[0][-1]/means[1][-1]
    report=dict(device=torch.cuda.get_device_name(),batches_per_mode=len(runs[0]),batch=4,
                columns=['fetch','prepare','forward_backward','total'],mean=means,median=medians,
                speedup=speed,raw=runs)
    Path('runs/sep-vae/benchmark.json').write_text(json.dumps(report,indent=2))
    print('mean / median online, cached',means,medians,'speedup',speed)
if __name__=='__main__':main()
