"""Isolated wall-clock profile, same foundation and samples, no optimizer or writes to training."""
import time,os,random,statistics as st,json
from pathlib import Path
import numpy as np,torch,yaml
from torch.utils.data import DataLoader
from .fast import TrainingRows,WindowSampler,D
from .text import RoboTwinTraining,equal
from .train import as_list
from robopilot.foundation import load_native
from common import save
def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()
def main():
    torch.manual_seed(350);random.seed(350);np.random.seed(350)
    cfg=yaml.safe_load((D/'train.yaml').read_text())
    out=D/'reports/timing'/os.environ.get('MLP_TASK_ID','local')
    out.mkdir(exist_ok=True)
    ds=TrainingRows()
    sm=WindowSampler(ds,cfg['sampling'],0,16,128,350)
    loader=DataLoader(ds,batch_size=128,sampler=sm,num_workers=2,drop_last=True,
            collate_fn=as_list,persistent_workers=True,multiprocessing_context='spawn')
    t=time.perf_counter()
    it=iter(loader)
    batches=[]
    for j in range(3):
        rows=next(it)
        batches.append(rows)
        print('pipelined input',j,time.perf_counter()-t,flush=True)
        t=time.perf_counter()
    native=load_native(Path(cfg['foundation'])/'checkpoint_step_154000.safetensors',device='cuda',checkpointing=True)
    model=RoboTwinTraining(native,**cfg['model']).train()
    model.prefix_mode=False
    bb=native.video_backbone
    evs=[]
    def begin(m,x):
        event=torch.cuda.Event(enable_timing=True);event.record();evs.append(event)
    hooks=[bb.text_encoder.register_forward_pre_hook(begin),
           bb.text_encoder.register_forward_hook(lambda m,x,y:begin(m,x))]
    times=[];refgrad={}
    quick=[]
    head=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,foundation=cfg['foundation'],trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),seed=350,batches=3)
    print(head,flush=True)
    def update():save(out/'profile.json',dict(**head,runs=times,text_compare=quick))
    def bench(samples,seed=350,ckpt=True,prefix=False,measure=True,preview=False,trim=False):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        evs.clear()
        torch.cuda.reset_peak_memory_stats()
        model.prefix_mode=prefix
        t=stamp()
        inputs,spatial=model.prepare(samples)
        if trim:
            from openwam.model.video_backbone.wan_backbone import _truncate_padded_context
            assert bb._variant.supports_context_truncation
            os.environ['OPENWAM_CONTEXT_TRUNC']='1'
            orig=inputs['context']
            inputs['context']=_truncate_padded_context(orig,int(inputs['seq_lens'].max()))
            length=inputs['context'].shape[1]
            assert (orig[:,length:]==0).all() and int(inputs['seq_lens'].max())<=length
            if inputs.get('context_mask') is not None:inputs['context_mask']=inputs['context_mask'][...,:length].contiguous()
        t1=stamp()
        enc=evs[0].elapsed_time(evs[1])/1000 if len(evs)==2 else None
        active=inputs.get('use_gradient_checkpointing',False)
        if not ckpt:inputs['use_gradient_checkpointing']=False
        values=model.compute_loss(inputs,spatial)
        t2=stamp()
        values['loss'].backward()
        t3=stamp()
        assert torch.isfinite(values['loss']).all()
        res=dict(trim=trim,b=len(samples),seed=seed,checkpoint=bool(inputs.get('use_gradient_checkpointing',False)),
                 default_ckpt=bool(active),prefix=prefix,prepare=t1-t,encoder=enc,forward=t2-t1,
                 backward=t3-t2,all=t3-t,windows_s=len(samples)/(t3-t),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 text_shape=list(inputs['context'].shape),lens_max=int(inputs['seq_lens'].max()),
                 loss={k:v.item() for k,v in values.items() if k!='loss_gpm'})
        if measure:
            if len(samples)==128:
                g=model.injector.projections[0].weight.grad.detach().flatten().float()
                if not prefix and not trim:refgrad[seed]=g.clone()
                if seed in refgrad:
                    ref=refgrad[seed]
                    res.update(injector_relative_gradient=float((ref-g).norm()/ref.norm()),
                               injector_gradient_cosine=float(torch.nn.functional.cosine_similarity(ref,g,dim=0)))
            times.append(res);update()
        print('pass',res,flush=True)
        model.zero_grad(set_to_none=True)
        if preview:return inputs,spatial
    bench(batches[0][:4],measure=False)
    if os.environ.get('TIMING_CONTEXT')=='1':
        # Two matched repeats. Alternate order of the two optimizations.
        for j in range(2):
            opts=[(False,False),(False,True),(True,True),(True,False)]
            if j:opts=[opts[0],*reversed(opts[1:])]
            for prefix,trim in opts:
                bench(batches[j],seed=350+j,prefix=prefix,trim=trim)
        for hook in hooks:hook.remove()
        print('context timing complete',flush=True)
        return
    for b in [4,32,64,128]:
        for j,rows in enumerate(batches):
            if b==64 and j>1:break
            bench(rows[:b],seed=350+j)
    # Original 512-token input vs. the upstream valid-prefix path.
    for j,rows in enumerate(batches):
        model.prefix_mode=False
        st0=stamp()
        a=model.prepare(rows)
        st1=stamp()
        model.prefix_mode=True
        b=model.prepare(rows)
        st2=stamp()
        x,y=a[0]['context'],b[0]['context']
        d=(x.float()-y.float())
        edit=[k for k in a[0] if not equal(a[0][k],b[0][k])]
        q=dict(batch=j,full=st1-st0,short=st2-st1,changed=edit,spatial_equal=equal(a[1],b[1]),
               seq_max=int(a[0]['seq_lens'].max()),exact=torch.equal(x,y),max_abs=d.abs().amax().item(),
               relative_l2=(d.norm()/x.float().norm()).item())
        del a,b,x,y,d
        print('compare',q,flush=True)
        quick.append(q);update()
    for j in range(2):bench(batches[j],seed=350+j,prefix=True)
    # Check recomputation overhead at an identical small batch, without touching the live run.
    for flag in [True,False]:
        for j in range(2):
            try:bench(batches[j][:8],seed=350+j,ckpt=flag)
            except torch.cuda.OutOfMemoryError:
                print('OOM for b8, ckpt',flag,flush=True);break
    for flag in [False,True]:
        for j in range(2):bench(batches[j],seed=350+j,prefix=flag,trim=True)
    for hook in hooks:hook.remove()
    print('profile done',flush=True)
if __name__=='__main__':main()
