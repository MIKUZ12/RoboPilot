"""Read terminal/first-update markers. Never use evaluation samples for optimization."""
import json,hashlib,os,subprocess,re,random
from pathlib import Path
from common import save
from .reader import D
R=D/'reports'

def read(name):
    return json.loads(Path(name).read_text())

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):h.update(part)
    return h.hexdigest()

def location():
    job=(R/'job.id').read_text().strip()
    assert re.fullmatch('t-[0-9]{14}-[a-z0-9]+',job)
    return D.parent/'runs'/job/'train'

def startup(root):
    submitted=read(R/'submitted.json')
    plan=read(R/'train_plan.json')
    cfg=read(root/'run.json')
    init=[json.loads(s) for s in (root/'metrics.jsonl').read_text().splitlines() if s and s.endswith('}')]
    start=next(x for x in init if x.get('event')=='ready')
    arch=next(x for x in init if x.get('event')=='architecture')
    loading=next(x for x in init if x.get('event')=='loading')
    assert submitted['job']==root.parent.name and int(submitted['priority'])>=6
    assert loading['ranks']==cfg['ranks']==plan['world']==16
    assert start['dataset']=='robotwin-v3.7' and start['preencoded']
    assert start['total']==plan['updates'] and start['global_batch']==plan['global_batch']
    assert arch['trainable']==6046344832 and arch['sep_projection']
    assert cfg['config']['model']['mode']=='joint' and 'mixed_start' not in cfg['config']['training']
    assert (root/'tos_transfer/run.json/verified').read_text()==digest(root/'run.json')
    step=[x for x in init if x.get('step') in (1,2,3) and 'loss' in x]
    assert [r['step'] for r in step]==[1,2,3] and all(x['frozen'] for x in step)
    assert all(min(x['parameter_delta_norm_max'].values())>0 for x in step[:2])
    assert min(step[1]['gradient_norm_max'].values())>0
    assert (root/'startup_passed').read_text().strip()=='3'
    result=dict(job=submitted['job'],priority=submitted['priority'],device=loading['device'],ranks=loading['ranks'],
                global_batch=start['global_batch'],updates=start['total'],startup_steps=len(step),model=arch['name'],
                lr=start['learning_rates'],text_prefix=step[-1]['prefix_text'],layers=arch['injection_layers'],
                trainable=arch['trainable'],peak_gib_rank0=step[-1]['peak_gib'],losses=[x['loss'] for x in step],
                step_s=[x['seconds_per_step'] for x in step],gradient_step2=step[1]['gradient_norm_max'],
                updated_step1=step[0]['parameter_delta_norm_max'],frozen=True)
    save(R/'startup.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)

def restore(root):
    from robopilot.tos_checkpoint import uri
    target=root/'robopilot.safetensors'
    tx=root/'tos_transfer'/target.name
    req=read(tx/'request')
    assert (tx/'verified').read_text()==req['sha256']
    if not target.exists():
        temp=target.with_suffix('.part')
        env={k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy')}
        subprocess.run(['/usr/bin/tosutil','cp',uri(root)+'/'+target.name,str(temp),'-p=6','-f','-vchecksum'],
                       env=env,stdout=subprocess.DEVNULL,check=True,timeout=1200)
        assert temp.stat().st_size==req['size'] and digest(temp)==req['sha256']
        temp.replace(target)
    else:
        assert target.stat().st_size==req['size'] and digest(target)==req['sha256']
    return dict(weight=str(target),uri=uri(root)+'/'+target.name,**req)

def smoke(root):
    from .data import TrainingRows,sample
    from robopilot.spatial import STATIC
    from robopilot.foundation import load_run
    from safetensors import safe_open
    import pyarrow.compute as pc
    import torch,numpy as np
    from benchmarks.utils.action_conversion import eef20d_to_ee16d
    from .reader import reader
    with safe_open(str(root/'robopilot.safetensors'),framework='pt',device='cpu') as fh:
        params=0
        for k in fh.keys():
            value=fh.get_tensor(k)
            params+=value.numel()
            if not torch.isfinite(value).all():raise ValueError(k)
    assert params==6046344832
    model=load_run(root)
    ds=TrainingRows()
    tab=ds.table.filter(pc.equal(ds.table['task_name'],'stack_blocks_three'))
    rows=tab.filter(pc.and_(pc.equal(tab['left_segments'],2),tab['left_reference_present']))
    assert len(rows)
    rec=rows.slice(0,1).to_pylist()[0]
    random.seed(350)
    x=sample(rec,False)
    obs={k:x[k] for k in STATIC+("prompt","proprio","proprio_mask","first_frame_image")}
    out=model.generate(obs,seed=350,steps=20)
    shp={k:list(out[k].shape) for k in ('action','rgb_latents','future_sep')}
    assert shp==dict(action=[1,32,80],rgb_latents=[1,48,3,24,20],future_sep=[1,11,2,48,40])
    assert all(out[k].isfinite().all() for k in shp)
    assert out['future_sep'][...,32:,:].count_nonzero()==0
    rd,_=reader(rec['task_name'])
    eef=rd.denormalize_action(out['action'][0].cpu())
    moves=np.stack([eef20d_to_ee16d(x) for x in eef])
    assert moves.shape==(32,16) and np.isfinite(moves).all()
    np.savez_compressed(R/'reload_example.npz',action=out['action'].cpu().numpy(),command=moves)
    return dict(shapes=shp,active_parameters=params,uid=rec['episode_uid'],t=rec['t'],seed=350,steps=20,
                prompt=x['prompt'],finite=True,command=list(moves.shape),simulation=False)

def finish(root):
    plan=read(R/'train_plan.json')
    steps=plan['updates']
    assert int((root/'complete').read_text())==steps
    assert not list(root.parent.glob('failed-*'))
    data=[json.loads(s) for s in (root/'metrics.jsonl').read_text().splitlines()]
    assert data[-1]['event']=='finished' and data[-1]['step']==steps
    tags=[x['step'] for x in data if x.get('event')=='checkpoint']
    period=read(root/'run.json')['config']['training']['save_every']
    assert tags==sorted(set(range(period,steps+1,period))|{steps})
    latest=root/'tos_transfer/checkpoints'/f'step_{steps:06d}'
    assert (latest/'latest/verified').exists() and (latest/'mp_rank_00_model_states.pt/verified').exists()
    for i in range(16):assert (latest/f'bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt/verified').exists()
    record=restore(root)
    save(R/'weights.json',record)
    test=smoke(root)
    save(R/'reload.json',test)
    print(json.dumps({**record,'test':test}),flush=True)
if __name__=='__main__':
    import sys
    root=location()
    if sys.argv[1:] == ['--finish']:finish(root)
    elif len(sys.argv)==1:startup(root)
    else:raise ValueError(sys.argv)
