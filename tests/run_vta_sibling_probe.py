"""Load one isolated official producer and frozen consumer per experimental arm."""
import sys,time
from dataclasses import replace
from pathlib import Path
from open_wam.evals.libero_policy_runtime import load_libero_policy_runtime
from open_wam.evals.libero_policy_composition import ActionConsumerLoadOptions,load_video_action_composition
import run_vta_val_baseline as native

folder=Path(sys.argv[1]);arm=sys.argv[2]
opt=replace(native.producer_options(),set_overrides=("inference.guidance_scale=1.0","training.enabled_objectives=[latent]"))
producer=load_libero_policy_runtime(opt)
comp=load_video_action_composition(primary_runtime=producer,primary_options=opt,consumer_options=ActionConsumerLoadOptions(
    config=native.IDM/"resolved_config.yaml",checkpoint=native.IDM/"model_state.pt",
    set_overrides=("backbone.load_text_conditioning=false",),runtime_device="cuda:1",action_device="cuda:1",frontend_device="cuda:1"))
for r in (producer,comp.runtime):r.pipeline.eval().requires_grad_(False)
while not (folder/'pair.json').exists():
    if (folder/'selection.failed').exists():raise RuntimeError('Train selection failed')
    time.sleep(5)
from vta_sibling_probe import run
run(folder,arm,producer,comp)
