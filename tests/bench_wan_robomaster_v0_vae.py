"""Compare CPU-offloaded and CUDA Wan VAE encoding on one real Train batch."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from idm_book_data import ROOT, VIEWS
from open_wam.configs.backbone import LingbotCompatibleVideoBackboneConfig
from open_wam.configs.enums import ReferenceAssetsDevicePolicy
from open_wam.contracts.video import ViewPlacement
from open_wam.data.raw_video import ConfiguredCanonicalVideoPreprocessor
from open_wam.models.visual_tower.reference_assets import LingbotReferenceAssets
from wan_robomaster_v0_data import Sampler, window


def compare(out):
    samples = Sampler(out / 'train_index.json', 4).draw(929, 2)
    clips = [window(item['row'], item['anchor']) for item in samples]
    cfg = yaml.safe_load((ROOT / 'ckpt/OpenWAM-VTA-LIBERO10/resolved_config.yaml').read_text())
    data = cfg['data']
    placements = tuple(ViewPlacement(**view) for view in data['view_layout'])
    prepare = ConfiguredCanonicalVideoPreprocessor(
        placements, data['canonical_height'], data['canonical_width'])
    video = prepare({
        placement.source_name: torch.from_numpy(np.stack([clip['views'][key] for clip in clips]))
        for placement, key in zip(placements, VIEWS, strict=True)
    }).video.cuda()
    config = LingbotCompatibleVideoBackboneConfig(
        pretrained_model_name_or_path=str(ROOT / 'ckpt/lingbot-va-base'),
        load_wan_vae_frontend=True, load_text_conditioning=False,
        reference_assets_device_policy=ReferenceAssetsDevicePolicy.CPU_OFFLOAD)
    assets = LingbotReferenceAssets.maybe_load(config)

    def encode_on(policy):
        assets.config = replace(config, reference_assets_device_policy=policy)
        torch.cuda.synchronize()
        started = perf_counter()
        latent = assets.encode_video(video, placements=placements, reset_cache=True)
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        parameter = next(assets.vae.parameters())
        assert parameter.dtype == torch.bfloat16 and not parameter.requires_grad
        return latent, elapsed, parameter.device.type

    gpu_policy = ReferenceAssetsDevicePolicy.RUNTIME
    encode_on(gpu_policy)
    gpu, gpu_s, gpu_device = encode_on(gpu_policy)
    repeated_gpu, _, _ = encode_on(gpu_policy)
    print(f'CUDA VAE batch of 8: {gpu_s:.3f} s', flush=True)
    cpu, cpu_s, cpu_device = encode_on(ReferenceAssetsDevicePolicy.CPU_OFFLOAD)
    assert gpu_device == 'cuda' and cpu_device == 'cpu'
    assert gpu.shape == cpu.shape == (8, 48, 5, 8, 16)
    diff = gpu.float() - cpu.float()
    result = dict(shape=list(gpu.shape), dtype=str(gpu.dtype), gpu_s=gpu_s, cpu_s=cpu_s,
                  peak_cuda_GiB=torch.cuda.max_memory_allocated() / 2**30,
                  max_abs=float(diff.abs().max()), mean_abs=float(diff.abs().mean()),
                  relative_l2=float(diff.norm() / cpu.float().norm()),
                  cosine=float(torch.nn.functional.cosine_similarity(gpu.float().flatten(),
                                                                    cpu.float().flatten(), dim=0)),
                  gpu_repeat_max_abs=float((gpu - repeated_gpu).abs().max()))
    (out / 'vae_cuda_benchmark.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    assert torch.isfinite(gpu).all() and torch.isfinite(cpu).all()


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('out', type=Path)
    compare(parser.parse_args().out)
