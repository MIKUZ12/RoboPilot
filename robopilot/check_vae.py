"""Check the causal VAE split independently of the new model."""
from pathlib import Path
import yaml

import torch
from safetensors import safe_open
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38
from openwam.model.video_backbone.wan.encode import encode_video, preprocess_video
from entity_dataset import EntityDataset


@torch.no_grad()
def check():
    root = Path(yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())["foundation"])
    vae = WanVideoVAE38().eval()
    prefix = "video_backbone.vae."
    with safe_open(str(root/"checkpoint_step_154000.safetensors"), framework="pt") as f:
        vae.load_state_dict({k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    vae.to("cuda", torch.bfloat16)
    ds = EntityDataset()
    x = torch.cat([preprocess_video(ds[i]["video"], dtype=torch.bfloat16, device="cuda") for i in (0, 577)])

    def encode(pixels):
        return encode_video(pixels.contiguous(), vae=vae)

    full = encode(x)
    altered = x.clone()
    altered[:, :, 1:] = altered[:, :, 1:].flip(2)
    same_prefix = encode(altered)
    altered[:, :, :5] = x[:, :, :5]
    same_group = encode(altered)
    print("per-group maximum change from permuting all future frames",
          (full-same_prefix).abs().amax((0, 1, 3, 4)).tolist())
    print("per-group maximum change from permuting the final group",
          (full-same_group).abs().amax((0, 1, 3, 4)).tolist())
    assert torch.equal(full[:, :, :1], same_prefix[:, :, :1])
    assert torch.equal(full[:, :, :2], same_group[:, :, :2])
    assert not torch.equal(full[:, :, 2:], same_group[:, :, 2:])
    single = encode(x[:1, :, :1])
    for case, ref in (("B1 T9", encode(x[:1])), ("B2 T1", encode(x[:, :, :1])), ("B2 T9", full)):
        diff = (ref[:1, :, :1]-single).abs().float()
        print(case, "vs B1 T1", diff.max().item(), diff.mean().item())


if __name__ == "__main__":
    check()
