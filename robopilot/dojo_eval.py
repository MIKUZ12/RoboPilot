"""Single-device RoboPilot evaluation. Native EE interface, no test-time expert labels."""
import os, sys, json, time, traceback
from pathlib import Path
from multiprocessing.connection import Listener
import torch
import numpy as np
from robopilot.model import RoboPilot
from robopilot.spatial import STATIC
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

root = Path(os.environ['OUT'])
cfg = json.loads((Path(os.environ['W'])/'run.json').read_text())['config']

def checkpoint_path():
    step = int(os.environ.get('RP_STEP', '35000'))
    return Path(os.environ['W'])/'checkpoints'/f'step_{step:06d}'/'mp_rank_00_model_states.pt'


def load():
    from accelerate import init_empty_weights
    with init_empty_weights():
        _, n, _ = build_architecture_from_ckpt_dir(cfg['foundation'], weights_required=False)
    model = RoboPilot(n, **cfg['model'])
    path = checkpoint_path()
    print('Reading checkpoint in place',path,flush=True)
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    print('Loading step', ck['global_steps'], flush=True)
    assert ck['global_steps'] == int(os.environ.get('RP_STEP','35000'))
    model.load_state_dict(ck['module'], strict=True, assign=True)
    del ck
    n.set_dtype_device(torch.bfloat16, torch.device('cuda:0'))
    model.to(device='cuda:0',dtype=torch.bfloat16)
    n.set_training_runtime(use_gradient_checkpointing=False)
    n.init_training_schedulers()
    print('Loaded', flush=True)
    return model.eval()

def empty():
    from entities import Sequence
    # With no IDs this constructor-free call returns the dataset's null tensors.
    return {k:torch.from_numpy(v) for k,v in Sequence.__new__(Sequence).inputs([None,None]).items() if k in STATIC}

def predict(m, obs, seed, *, record=None):
    with torch.no_grad():
        y = m.generate(obs, steps=10, seed=seed)
    assert all(torch.isfinite(y[k]).all() for k in ('action','future_gpm','rgb_latents'))
    if record is not None:
        from robopilot.spatial import Layout
        slots = Layout.from_present(obs['entity_present'][None]).slots[0]
        record.parent.mkdir(exist_ok=True)
        tmp = record.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, prediction=y['future_gpm'][0].float().cpu().numpy(),
                            input_plan=obs['entity_plans'].cpu().numpy(), slots=slots.cpu().numpy(),
                            types=obs['entity_types'].cpu().numpy(), seed=seed,
                            reference=obs['reference_entities'].cpu().numpy(),
                            normalized_action=y['action'][0].float().cpu().numpy())
        tmp.replace(record)
    return y['action'][0].cpu()

def offline(m, tasks):
    from entity_dataset import EntityDataset
    import pyarrow.compute as pc
    ds=EntityDataset()
    for name in tasks:
        dest=root/(name+'.offline.json')
        if dest.exists(): continue
        idx=pc.indices_nonzero(pc.equal(ds.table['task_name'],name)).to_numpy()
        rows=ds.table.slice(int(idx[0]),int(idx[-1]-idx[0]+1)).to_pandas()
        rows=rows[(rows.task_name==name)&(rows.left_plan_id.notna()|rows.right_plan_id.notna())]
        for i in rows.index:
            j=int(i+idx[0])
            x=ds[j]
            if x['action_mask'].sum()==640 and x['entity_present'].any():break
        else: raise ValueError(name)
        valid=x['action_mask']
        common={k:x[k] for k in ('prompt','first_frame_image','proprio','proprio_mask')}
        a=predict(m,{**common,**{k:x[k] for k in STATIC}},42)
        b=predict(m,{**common,**empty()},42)
        def mae(p,q):return (p-q).abs()[valid].mean().item()
        data=dict(task=name,index=j,**ds.table.slice(j,1).to_pylist()[0],
                  guided=mae(a,x['action']),empty=mae(b,x['action']),delta=mae(a,b))
        print(data,flush=True)
        dest.write_text(json.dumps(data))

def adapter():
    sys.path.append(os.environ['D'])
    from XPolicyLab.policy.OpenWAM.model import Model
    from openwam.dataloader.robodojo_contract import arx_x5_calibration
    from openwam.dataloader.transforms.multiview import format_prompt_for_inference
    from openwam.dataloader.utils import poses
    # Only the official model's observation + action conversion methods are needed.
    api=Model.__new__(Model)
    api.default_instruction=''
    api._poses=poses
    api._calibration=arx_x5_calibration()
    api._format_prompt=format_prompt_for_inference
    return api

def serve(m):
    from native import reader
    from openwam.dataloader.robodojo import map_to_unify
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout
    ds=reader('stack_blocks')
    api=adapter()
    static=empty()
    agent_mode=os.getenv('RP_TERRA')=='1'
    if agent_mode:
        sys.path.insert(0,os.environ['P']+'/code/Steer-S1')
        from robopilot.dojo_terra import Terra,Segmenter
        sam=Segmenter('cuda')
    with Listener(os.environ['SOCKET']) as server:
        print('Ready',flush=True)
        while True:
            agent=None
            with server.accept() as conn:
                try:
                    while True:
                        if agent_mode:
                            frame,task,raw,request=conn.recv()
                            if agent is None:agent=Terra(task,root/os.environ['TAG']/task/'terra',sam)
                            agent.update_obs(raw)
                            if not request:continue
                            static=agent.plan()
                        else:
                            frame,raw=conn.recv()
                        obs=api._encode_obs(raw)
                        im=assemble_multiview_layout(obs['images'],list(obs['images']),384,320)
                        state=ds._normalizer.normalize(np.asarray([obs['state']],np.float32))
                        y,mask=map_to_unify(state,ds._unify_dst_index,80)
                        x=dict(**static,first_frame_image=[im],prompt=obs['prompt'],
                               proprio=torch.from_numpy(y),proprio_mask=torch.from_numpy(mask)[None])
                        record = None
                        if agent_mode and os.getenv('RP_SAVE_GPM') == '1':
                            record = agent.folder/'gpm'/f'gpm_{frame:04d}.npz'
                        a=predict(m,x,42+frame,record=record)
                        native=ds.denormalize_action(a.numpy())
                        cmd=api._eef20_chunk_to_native(native)
                        if agent_mode and os.getenv('RP_PAIRED')=='1':
                            pair={'executed':native}
                            if (static['entity_types']==2).any():
                                for name in ('tcp','empty','minus','plus'):
                                    cond=empty() if name=='empty' else agent.live.condition(name)
                                    pred=predict(m,{**x,**cond},42+frame)
                                    pair[name]=ds.denormalize_action(pred.numpy())
                            np.savez(agent.folder/f'paired_{frame:04d}.npz',**pair)
                        print(frame,obs['prompt'],a.abs().max().item(),flush=True)
                        if agent_mode:agent.returned(cmd)
                        conn.send([{k:v.tolist() for k,v in step.items()} for step in cmd])
                except EOFError: pass
                except Exception:
                    traceback.print_exc()
                    conn.send(None)
                finally:
                    if agent is not None:agent.close()

if __name__=='__main__':
    m=load()
    if sys.argv[1]=='offline':offline(m,json.loads((root/'tasks.json').read_text()))
    else:serve(m)
