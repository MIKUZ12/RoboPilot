"""RoboPilot V3.7 frozen closed-loop server. Receipts contain measured public observations and actual commands only."""
from pathlib import Path
import json,os,time,sys,traceback
from multiprocessing.connection import Listener
import numpy as np,torch,cv2
from adapter37 import adapter
from memory37 import read,write,digest
def append_memory(*a):
    from memory37 import append_memory as method
    return method(*a)
def runtime():
    from native import reader
    from openwam.dataloader.robodojo import map_to_unify
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout
    ds=reader('stack_blocks')
    api=adapter()
    sys.path.insert(0,os.environ['STEER_S1_ROOT'])
    from terra_history import Terra,Segmenter,build_task_recipe
    return ds,api,map_to_unify,assemble_multiview_layout,Terra,Segmenter,build_task_recipe
def project(ds,map_to_unify,assemble,obs,static):
    im=assemble(obs['images'],list(obs['images']),384,320)
    state=ds._normalizer.normalize(np.asarray([obs['state']],np.float32))
    y,mask=map_to_unify(state,ds._unify_dst_index,80)
    return dict(**static,first_frame_image=[im],prompt=obs['prompt'],
                proprio=torch.from_numpy(y),proprio_mask=torch.from_numpy(mask)[None])
def serve(m):
    ds,api,map_to_unify,assemble,Terra,Segmenter,build_recipe=runtime()
    sam=Segmenter('cuda')
    root=Path(os.environ['DE'])/'trials'
    with Listener(os.environ['SOCKET']) as server:
        print('Ready',flush=True)
        while True:
            agent=None;folder=None;observed=[];commands=[];blocks=[];tcp=[];cmd_tcp=[]
            with server.accept() as conn:
                try:
                    while True:
                        frame,task,tag,raw,request=conn.recv()
                        if agent is None:
                            folder=root/tag/task
                            assert (folder/'read.json').is_file()
                            agent=Terra(task,folder/'terra',sam)
                        assert folder==root/tag/task
                        if not request:
                            agent.rawstate=raw['state']
                            agent.update_obs(raw)
                            obs=api._encode_obs(raw)
                            observed.append(obs['state'])
                            tcp.append(agent._batch[agent._order[0]]['state'].copy())
                            continue
                        assert raw is None
                        assert len(commands)==frame and len(observed)==sum(map(len,commands))+1
                        info=agent._batch[agent._order[0]]
                        if not frame:
                            recipe=build_recipe(info['detailed_instruction'],task)
                            write(folder/'scene.json',dict(task=task,tag=tag,instruction=info['instruction'],recipe=recipe,prompt=obs['prompt'],
                                state=obs['state'],cameras={k:dict(shape=list(np.asarray(im).shape),sha256=__import__('hashlib').sha256(np.asarray(im).tobytes()).hexdigest(),std=float(np.std(im))) for k,im in obs['images'].items()}))
                            assert np.std(np.asarray(obs['images']['head_camera']))>3
                        import monitor_history as monitor37
                        agent.block_number=frame
                        agent.measured=None
                        if frame:
                            d=blocks[-1]['decision']
                            previous_input=read(folder/'terra'/('input_%04d.json'%d))
                            agent.measured=monitor37.dojo_motion(tcp[-len(cmd_tcp[-1])-1:],cmd_tcp[-1],previous_input)
                        static=agent.plan()
                        start=time.monotonic()
                        if agent.direct is not None:
                            assert static is None and agent.guidance['route'] in ('HOLD','KEYPOSE')
                            ishold=agent.guidance['route']=='HOLD'
                            assert ishold or frame>0
                            cmd=agent.direct
                            native=np.stack([api._state_to_eef20(z) for z in cmd]).astype(np.float32)
                            assert native.shape==((1 if ishold else 32),20) and np.isfinite(native).all()
                            assert all(np.allclose(x[k],y[k],atol=2e-5) or (k.endswith('_ee_pose') and np.allclose(x[k][:3],y[k][:3],atol=2e-5) and np.allclose(x[k][3:],-y[k][3:],atol=2e-5)) for x,y in zip(cmd,api._eef20_chunk_to_native(native)) for k in x)
                        else:
                            assert agent.guidance['route']=='WAM'
                            x=project(ds,map_to_unify,assemble,obs,static)
                            with torch.inference_mode():out=m.generate(x,steps=20,seed=42+frame)
                            for k,shape in [('action',(1,32,80)),('future_sep',(1,11,2,48,40)),('rgb_latents',(1,48,3,24,20))]:
                                assert tuple(out[k].shape)==shape and torch.isfinite(out[k]).all()
                            a=out['action'][0].float().cpu().numpy()
                            native=ds.denormalize_action(a)
                            assert native.shape==(32,20) and np.isfinite(native).all()
                            cmd=api._eef20_chunk_to_native(native)
                        commands.append(native.copy())
                        from benchmarks.robodojo.gpt.visual_wam.online import robodojo_link6_to_eef20d
                        cmd_tcp.append(np.stack([robodojo_link6_to_eef20d(z['left_ee_pose'],z['right_ee_pose'],z['left_ee_joint_state'],z['right_ee_joint_state']) for z in cmd]))
                        idx=agent.chunk['decision'];g=agent.guidance
                        blocks.append(dict(frame=frame,decision=idx,begin=len(observed)-1,requested=len(cmd),route=g['route'],execution=agent.applied,review_use=g['review_use'],review_cue=g['review_cue'],seed=42+frame if agent.direct is None else None,seconds=time.monotonic()-start,
                              subtask=agent.prev['intent'],mode=g['mode'],boxes=g['target_bboxes'],labels=g['target_labels'],
                              update=[g['left_update'],g['right_update']],fallbacks=agent.live.fallbacks))
                        if agent.direct is None and not (folder/'first.json').exists():
                            write(folder/'first.json',dict(when=time.time(),block=blocks[-1],action_shape=list(a.shape),
                                  active=static['entity_types'].tolist(),observations=len(observed),seed=42+frame))
                        agent.returned(cmd)
                        print('generated',task,frame,idx,flush=True)
                        conn.send([{k:v.tolist() for k,v in step.items()} for step in cmd])
                except EOFError:pass
                except Exception:
                    if folder is not None:(folder/'policy_error').write_text(traceback.format_exc())
                    traceback.print_exc()
                    try:conn.send(None)
                    except Exception:pass
                finally:
                    if agent is not None:
                        try:
                            agent.close()
                        except Exception:traceback.print_exc()
                        assert len(commands)==len(blocks)
                        offsets=np.cumsum([0]+list(map(len,commands)),dtype=np.int64)
                        for b in blocks:
                            b['observed']=max(0,min(b['requested'],len(observed)-1-b['begin']))
                        flatten=lambda items: np.concatenate(items,axis=0) if items else np.empty((0,20),np.float32)
                        # Separate schema prevents legacy tools from silently assuming 32 per return.
                        np.savez_compressed(folder/'public_variable.npz',control=flatten(commands),obs=np.asarray(observed),
                            tcp=np.asarray(tcp),cmd_tcp=flatten(cmd_tcp),requested_offsets=offsets,
                            observed_offsets=np.minimum(offsets,max(0,len(observed)-1)))
                        write(folder/'blocks.json',blocks)
if __name__=='__main__':
    if '--dry' in sys.argv:
        ds,api,*_=runtime()
        print('adapter',ds._unify_dst_index,len(ds))
    else:
        from robopilot.foundation import load_run
        m=load_run(os.environ['W'])
        m.requires_grad_(False)
        assert not m.training and not any(p.requires_grad for p in m.parameters())
        serve(m)
