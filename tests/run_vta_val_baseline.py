"""LIBERO Val handoff using the OpenWAM generated_video_then_action planner."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
import json
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch
from open_wam.evals import libero_policy_composition as composition_module
from open_wam.evals.libero_policy_composition import ActionConsumerLoadOptions, load_video_action_composition
from open_wam.evals.libero_policy_inputs import _prepare_policy_visual_outputs
from open_wam.evals.libero_policy_planner import LiberoPolicyPlanner, LiberoPlannerSession
from open_wam.evals.libero_policy_rollout import LiberoPolicyEpisodeOptions
from open_wam.evals.libero_policy_runtime import (CURRENT_FRONTEND_ENCODE_MODE, LiberoPolicyLoadOptions,
                                                  LiberoPolicyRuntimeRole,load_libero_policy_runtime)
from open_wam.evals.libero_episode_artifacts import LiberoEpisodeArtifacts
from open_wam.evals.video_artifacts import decode_latent_video_chunks,to_uint8
from open_wam.integrations.libero_rollout import extract_libero_rollout_observation, libero_observation_window_to_views
from open_wam.runtime.planning_contracts import PlannerRequest
from open_wam.utils.seeding import preserve_rng_state

from idm_book_contact_replay import replay
from idm_book_data import ROOT, Demo, SEED, VIEWS, write_json
from idm_book_sim import ContactTrace, make_env, start_demo, state8
from vta_val_reference import OUT, check_val

PROMPT="pick up the book and place it in the back compartment of the caddy"
ROUTE="generated_video_then_action"
VTA=ROOT/"ckpt/OpenWAM-VTA-LIBERO10"
IDM=ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k"
LIMIT=800


def producer_options():
    return LiberoPolicyLoadOptions(config=VTA/"resolved_config.yaml",checkpoint=VTA/"model_state.pt",
        merge_checkpoint_runtime_config=False,set_overrides=(),source="locked book Val",checkpoint_error="VTA required",
        raw_window_frames=None,startup_model_obs_frames=1,startup_env_init_steps=1,inference_window_size=30,
        rollout_frame_chunk_size=4,action_only_rollout=False,policy_action_route=ROUTE,execute_action_steps=16,
        execute_frame_chunk_size=None,frontend_encode_mode=CURRENT_FRONTEND_ENCODE_MODE,reset_policy_state_each_chunk=False,
        runtime_device="cuda:0",action_device="cuda:0",frontend_device="cuda:0",decode_device="cuda:0",
        allow_deprecated_libero_config=False,allow_deprecated_frontend_encode_mode=False,runtime_role=LiberoPolicyRuntimeRole.VIDEO_PRODUCER)

def load_pair():
    opts=producer_options()
    producer=load_libero_policy_runtime(opts)
    comp=load_video_action_composition(primary_runtime=producer,primary_options=opts,consumer_options=ActionConsumerLoadOptions(
        config=IDM/"resolved_config.yaml",checkpoint=IDM/"model_state.pt",set_overrides=("backbone.load_text_conditioning=false",),
        runtime_device="cuda:1",action_device="cuda:1",frontend_device="cuda:1"))
    assert comp is not None and not comp.runtime.pipeline.visual_tower.frontend.reference_assets.has_text_encoder
    assert producer.config.inference.video_num_inference_steps==20 and producer.config.inference.guidance_scale==5
    for rt in (producer,comp.runtime):
        rt.pipeline.eval().requires_grad_(False)
    return producer,comp


class ValPlanner(LiberoPolicyPlanner):
    """The consumer session, frontend, and denoising context all receive task_text=None."""
    def start(self,observations):
        if self.resources.use_lingbot_streaming_vae:
            for rt in (self.resources,self.consumer):
                rt.pipeline.visual_tower.reset_runtime_state()
        return LiberoPlannerSession(self.resources.runner.reset(task_text=(self.prompt,)),
            self.consumer.runner.reset(task_text=None),
            tuple(LiberoEpisodeArtifacts.copy_observation(obs) for obs in observations))

    def _encode(self,runtime,session,observations,*,streaming,preserve=False,isolate_rng=False):
        if runtime is not self.consumer:
            return super()._encode(runtime,session,observations,streaming=streaming,preserve=preserve,isolate_rng=isolate_rng)
        assert session.task_text is None
        views=libero_observation_window_to_views(observations,device=runtime.frontend_device)
        with preserve_rng_state() if isolate_rng else nullcontext():
            return _prepare_policy_visual_outputs(runtime.pipeline,views=views,task_text=None,
                frontend_device=runtime.frontend_device,runtime_device=runtime.runtime_device,
                use_streaming_frontend=streaming,preserve_stream_cache=preserve,text_context=None,negative_text_context=None)


def planner(rt,comp,ep,kind,obs,*,task_id=9):
    opts=LiberoPolicyEpisodeOptions(benchmark="libero_10",task_id=task_id,episode_idx=ep,
        max_timestep=LIMIT,max_chunks=None,execute_action_steps=16,execute_frame_chunk_size=None,
        rollout_frame_chunk_size=4,inference_window_size=30,action_only_rollout=False,
        policy_action_route=ROUTE,reset_policy_state_each_chunk=False,max_imagined_latent_frames=None,
        output_dir=OUT,suffix=kind,video_fps=20,seed=SEED,skip_comparison_video=True)
    sink=LiberoEpisodeArtifacts([obs],coordinates=dict(task_id=task_id,episode_idx=ep),skip_comparison_video=True,max_imagined_latent_frames=None)
    pl=ValPlanner(rt,opts,sink,prompt=PROMPT if kind=="text" else "",initial_timestep=0,composition=comp)
    return pl,pl.start([obs])


@contextmanager
def instrument(rt,comp,rec):
    build=composition_module._build_infer_context
    def no_language(prompt,**kw):
        return replace(build("",**kw),task_text=None)
    def timer(stage,runner,device):
        original=runner.infer_prepared_step
        def call(**kw):
            if stage=="A":
                assert kw["context"].task_text is None and kw["session"].task_text is None
            torch.cuda.synchronize(device)
            start=time.perf_counter()
            out=original(**kw)
            torch.cuda.synchronize(device)
            rec[stage]=time.perf_counter()-start
            if stage=="VTA":
                rec["pred"]=out.infer_output.policy_output.generated_video.latents.detach()
                rec["i0"]=kw["visual_outputs"].frontend.video_latents[:,:,-1:].detach()
            return out
        return patch.object(runner,"infer_prepared_step",call)
    with ExitStack() as stack:
        stack.enter_context(patch.object(composition_module,"_build_infer_context",no_language))
        stack.enter_context(timer("VTA",rt.runner,rt.runtime_device))
        stack.enter_context(timer("A",comp.runtime.runner,comp.runtime.runtime_device))
        yield


def mem(devices=(0,1)):
    return [dict(allocated_GiB=torch.cuda.max_memory_allocated(d)/2**30,
                 reserved_GiB=torch.cuda.max_memory_reserved(d)/2**30) for d in devices]


def first_request(rt,comp,ep,kind,obs,*,task_id=9):
    pl,session=planner(rt,comp,ep,kind,obs,task_id=task_id)
    return pl,PlannerRequest(session,(obs,),(),0,0,False,"val",0)


def block(rt,comp,ep,kind,obs):
    pl,req=first_request(rt,comp,ep,kind,obs)
    devices=tuple(dict.fromkeys((rt.runtime_device,comp.runtime.runtime_device)))
    for d in devices:
        torch.cuda.synchronize(d)
        torch.cuda.reset_peak_memory_stats(d)
    rec={}
    start=time.perf_counter()
    with instrument(rt,comp,rec):
        output=pl.plan(req)
    rec["total"]=time.perf_counter()-start
    rec["memory"]=mem(devices)
    rec["actions"]=np.stack([s.raw_action for s in output.steps])
    assert rec["pred"].shape==(1,48,4,8,16)
    return rec


def decoded(rt,rec):
    z=torch.cat((rec["i0"],rec["pred"]),dim=2)
    images=[to_uint8(decode_latent_video_chunks(rt.pipeline,[view.contiguous()],decode_device=rt.runtime_device))
            for view in z.chunk(2,dim=-1)]
    assert all(view.shape==(17,128,128,3) for view in images)
    return np.concatenate(images,axis=2)


def expert_obs(demo,t):
    env=make_env()
    try:
        start_demo(env,demo)
        env.step(demo.actions[0])
        return extract_libero_rollout_observation(env.set_init_state(demo.states[t+1]))
    finally:
        env.close()


def panels(rt,comp):
    check_val(14)
    demo=Demo(14)
    g=int(np.where(demo.actions[1:,6]>0)[0][0])
    directory=OUT/"single"
    directory.mkdir(exist_ok=True)
    for t in (0,g-8):
        obs=expert_obs(demo,t)
        gt=np.concatenate([np.ascontiguousarray(demo.images[k][t:t+17,::-1]) for k in VIEWS],axis=2)
        frames={"GT":gt}
        metrics={}
        for kind in ("text","empty"):
            rec=block(rt,comp,14,kind,obs)
            frames[kind]=decoded(rt,rec)
            metrics[kind]={k:rec[k] for k in ("VTA","A","total","memory")}
            metrics[kind]["actions"]=rec["actions"].tolist()
        np.savez_compressed(directory/f"t{t}_rgb.npz",**frames)
        canvas=Image.new("RGB",(256*5,3*150))
        draw=ImageDraw.Draw(canvas)
        for row,(label,video) in enumerate(frames.items()):
            for col,i in enumerate((0,4,8,12,16)):
                canvas.paste(Image.fromarray(video[i]),(256*col,150*row+20))
                draw.text((256*col+3,150*row+3),f"{label}   obs {t+i}   agent | wrist",fill="white")
        canvas.save(directory/f"t{t}_views.png")
        write_json(f"t{t}.json",dict(demo=14,t=t,seed=SEED,text=PROMPT,results=metrics),directory)


def live(rt,comp,ep,kind):
    check_val(ep)
    folder=OUT/kind
    folder.mkdir(exist_ok=True)
    demo=Demo(ep)
    if not (folder/f"sim_{ep}_{kind}.json").is_file():
        env=make_env()
        try:
            start_demo(env,demo)
            env.step(demo.actions[0])
            obs=env.set_init_state(demo.states[1])
            start=state8(obs); trace=ContactTrace(env)
            scene=extract_libero_rollout_observation(obs)
            pl,req=first_request(rt,comp,ep,kind,scene)
            chunks=[];rec={}
            with instrument(rt,comp,rec):
                for j in range(0,LIMIT,16):
                    initial_q=state8(obs).copy()
                    pred=pl.plan(req); history=[scene]; cmds=[]
                    for step in pred.steps:
                        act=np.clip(step.raw_action,-1,1)
                        obs,reward,done,_=env.step(act)
                        scene=extract_libero_rollout_observation(obs)
                        history.append(scene);cmds.append(act.copy())
                        trace.record(state8(obs),reward,env.check_success())
                        pl.artifacts.executed(act,scene,timestep=j+len(cmds),terminal=bool(done),success=env.check_success())
                        if done: break
                    chunks.append(dict(j=j,observed_state=initial_q.tolist(),actions=np.asarray(cmds).tolist(),VTA=rec["VTA"],A=rec["A"]))
                    if done: break
                    req=PlannerRequest(pred.session,tuple(history),tuple(cmds),j,j+len(cmds),True,"val",len(chunks))
            data=dict(demo=ep,arm=kind,initial_state=start.tolist(),steps=len(trace.rows),chunks=chunks,
                physical_trace=trace.rows,summary=trace.summary(float(abs(start[-2]-start[-1]))),
                horizon=LIMIT,paired_horizon=demo.length-1,seed=SEED)
            write_json(f"sim_{ep}_{kind}.json",data,folder)
        finally:
            env.close()
    if not (folder/f"contact_{ep}_{kind}.json").is_file():
        replay(demo,kind,folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--single",action="store_true")
    parser.add_argument("--cases",nargs="*",default=[])
    args=parser.parse_args()
    pair=load_pair()
    if args.single: panels(*pair)
    for item in args.cases:
        ep,kind=item.split("-")
        assert kind in ("empty","text")
        live(*pair,int(ep),kind)
