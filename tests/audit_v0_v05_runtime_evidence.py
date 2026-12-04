"""CPU-only runtime configuration resolution and existing episode log extraction."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
import json
from unittest.mock import patch

from idm_book_data import ROOT, write_json
from open_wam.configs.enums import PolicyOutputModality
from open_wam.evals import libero_policy_runtime as runtime
from run_b1_mixed import joined_options
from wan_robomaster_v0_data import read


class CapturedConfig(Exception):
    def __init__(self,config):
        self.config=config


def resolve(options):
    def stop_before_build(config):
        raise CapturedConfig(config)
    with patch.object(runtime,'build_variant_pipeline_from_config',stop_before_build):
        try:
            runtime.load_libero_policy_runtime(options)
        except CapturedConfig as found:
            return asdict(found.config)
    raise RuntimeError('Actual loader did not hit pre-build config capture')


def events_until_first_route(log):
    events=[]
    for line in log.open():
        if line.startswith(('VAL_CLOSED order 4 7 0 ','ADAPTIVE_DONE order 4_7 0 ')):
            break
        if line.startswith('[task_4_episode_7_chunk_') and ' {' in line:
            info=json.loads(line[line.index(' {')+1:])
            if info['chunk_index']<3:
                events.append(info)
    return events


def trim(rows):
    out=[]
    for j in range(3):
        group=[x for x in rows if x['chunk_index']==j]
        inference=next(z for z in group if z['phase']=='infer')
        d=inference['policy_debug']
        c=d.get('dual_expert_packed_history_debug',{})
        product=inference['video_action_composition']['producer_policy_debug']
        p=product.get('dual_expert_packed_history_debug',{})
        later=[g for g in group if g['phase'] in ('packed_history_warmup','video_action_composition_packed_history_warmup')]
        first=inference['env_timestep_before']
        out.append(dict(chunk=j,control_state_index=first,obs_rgb_indices=[0] if j==0 else list(range(first-15,first+1)),
                video_generation_frame_indices=list(range(product['generation_frame_start'],product['generation_frame_start']+4)),
                action_transition_indices=list(range(first,first+inference['execute_action_steps'])),
                action_arrival_state_indices=list(range(first+1,first+inference['execute_action_steps']+1)),
                generated_tensor=product.get('generated_video',{}),
                producer_history=p,consumer_history=c,
                action_conditioning_mode=d.get('action_conditioning_mode'),
                consumer_inference_seed=inference['video_action_composition']['action_consumer_inference_seed'],
                only_video_producer=product.get('dual_expert_video_only_rollout'),
                consumer_debug={k:v for k,v in d.items() if any(s in k for s in ('generalist','history_policy','forced_video'))},
                next_commit_events=later))
    return out


def main(post, oracle, out):
    producer=joined_options('cpu')
    consumer=replace(producer,config=ROOT/'ckpt/OpenWAM-IDM-Mixed-CF64k/resolved_config.yaml',
                    checkpoint=ROOT/'ckpt/OpenWAM-IDM-Mixed-CF64k/model_state.pt',
                    set_overrides=('backbone.load_text_conditioning=false',),
                    runtime_role=runtime.LiberoPolicyRuntimeRole.VIDEO_CONDITIONED_ACTION_CONSUMER,
                    provided_conditioning_modalities=(PolicyOutputModality.VIDEO,))
    config=dict(producer=resolve(producer),consumer=resolve(consumer),
               capture='actual evaluator loader intercepted immediately before build. Device-only option set to CPU for this audit')
    with (out/'resolved_runtime_configs.json').open('w') as f:
        json.dump(config,f,indent=2,default=str)
    e=read(oracle/'contract_audit.json')
    old=next(p for p in sorted(post.glob('val_gpu*.log'))
        if 'VAL_CLOSED order 4 7 0 ' in p.read_text())
    fixed=trim(events_until_first_route(old))
    adaptive=trim(events_until_first_route(oracle/'adaptive_0.log'))
    for d,c in zip(fixed,e['consecutive_injector']['chunks'],strict=True):
        d['injector']=c
    record=read(oracle/'val_step2000/order/4_7/0/oracle_schedule.json')['blocks'][:3]
    for d,c in zip(adaptive,record,strict=True):
        d['injector']=c
    write_json('first_three_chunks.json',dict(fixed=fixed,adaptive=adaptive,
        sources=dict(fixed_infer_log=str(old),adaptive_infer_log=str(oracle/'adaptive_0.log'),
                     fixed_conditions_origin=e['consecutive_injector']['origin'])),out)
    for stage,items in (('FIXED',fixed),('ADAPTIVE',adaptive)):
        for d in items:
            k=d['injector']
            print(stage,d['chunk'],d['control_state_index'],d['video_generation_frame_indices'],
                  d['action_transition_indices'][0],d['action_transition_indices'][-1],
                  d['producer_history']['past_clean_latent_frames'],d['consumer_history']['past_clean_latent_frames'],
                  d['consumer_inference_seed'],k['target'],k.get('nominal_source_indices',k.get('source_indices')),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    for key in ('post','oracle','out'):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    main(a.post,a.oracle,a.out)
