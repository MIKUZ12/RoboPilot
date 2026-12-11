"""Keep Oracle hooks confined to the Isaac client process."""
import runpy

import torch

torch.ones(1, device="cuda:0").item()
print("[preflight] CUDA working before Isaac Sim", flush=True)

import suite_adapters
from experiments.robopilot_exp0.oracle import install

suite_adapters.install_client({2})
install()
runpy.run_module("benchmarks.robodojo.eval_client", run_name="__main__", alter_sys=True)
