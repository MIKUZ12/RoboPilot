"""Static per-entity motion encoding and injection into native video blocks."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .spatial import Layout, PATHS


def fourier(x, bands=6):
    frequencies = math.pi * 2 ** torch.arange(bands, device=x.device, dtype=torch.float32)
    phase = x.float().unsqueeze(-1) * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class MotionEncoder(nn.Module):
    """The same weights process every segment. No schedule, time or GT state."""
    def __init__(self, width=256, heads=8):
        super().__init__()
        self.path_cnn = nn.Sequential(
            nn.Conv2d(2, width//4, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width//4, width, 3, 2, 1))
        self.xy = nn.Linear(24, width)
        self.order = nn.Linear(12, width)
        self.kind = nn.Embedding(3, width)
        self.arm = nn.Embedding(2, width)
        self.ordinal = nn.Embedding(PATHS, width)
        self.slot = nn.Embedding(PATHS, width)
        self.has_ref = nn.Embedding(2, width)
        self.shared_ref = nn.Linear(width, width, bias=False)
        self.entity_norm = nn.LayerNorm(width)
        self.query = nn.Parameter(torch.randn(80, width) / math.sqrt(width))
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        yy, xx = torch.meshgrid((torch.arange(8)+.5)/8, (torch.arange(10)+.5)/10, indexing="ij")
        self.register_buffer("grid", torch.stack([xx, yy], -1).reshape(80, 2), persistent=False)

    def forward(self, x, layout: Layout):
        present = x["entity_present"]
        b, _, k = present.shape
        device, dtype = present.device, self.query.dtype
        refs = x["reference_present"] & present
        mask = x["reference_entities"].flatten(0, 2).unsqueeze(1)
        mask = F.avg_pool2d(mask.float(), 8).to(dtype) * refs.reshape(-1, 1, 1, 1)
        path = x["entity_plans"][..., :32, :].reshape(-1, 1, 32, 40).to(dtype)
        spatial = self.path_cnn(torch.cat([path, mask], 1))
        spatial = spatial.flatten(2).transpose(1, 2).reshape(b, 2*k, 80, -1)
        position = self.xy(fourier(self.grid).to(dtype))
        spatial = spatial + position

        # 320 x 256 head pixels. Use a point index independent of batch padding.
        pts = x["entity_paths"].float().flatten(1, 2)
        xy = (pts+.5) / pts.new_tensor([320, 256])
        order = torch.arange(pts.shape[2], device=device)[:, None] / 32
        waypoints = self.xy(fourier(xy).to(dtype)) + self.order(fourier(order).to(dtype))
        segment = (self.kind(x["entity_types"]) + self.arm.weight[None, :, None, :]
                   + self.ordinal.weight[:k] + self.slot(layout.slots)
                   + self.has_ref(refs.long())).flatten(1, 2)
        # Reference IDs are opaque. Aggregate only via equality of nonempty IDs.
        ids = x["reference_ids"].flatten(1, 2).masked_fill(~refs.flatten(1, 2), 0)
        same = (ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] != 0)
        weights = same.float() / same.sum(-1, keepdim=True).clamp_min(1)
        segment = segment + self.shared_ref(weights.to(dtype) @ segment)
        tokens = torch.cat([spatial, waypoints], 2) + segment.unsqueeze(2)
        tokens = self.entity_norm(tokens.flatten(1, 2))
        keep = torch.cat([present[..., None].expand(-1, -1, -1, 80),
                          x["point_present"] & present[..., None]], -1).flatten(1)
        guided = keep.any(1)
        # One dummy key for rows without a plan. Remove those rows at the output.
        keep[:, 0] |= ~guided
        q = (self.query + position).expand(b, -1, -1)
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=~keep, need_weights=False)
        return self.norm(out).masked_fill(~guided[:, None, None], 0)


class MotionInjector(nn.Module):
    def __init__(self, layers, width, video_dim):
        super().__init__()
        # Bias-free also guarantees zero on unconditioned rows after fine-tuning.
        self.projections = nn.ModuleList(nn.Linear(width, video_dim, bias=False) for _ in range(layers))
        for proj in self.projections:
            nn.init.zeros_(proj.weight)

    def forward(self, layer, features, hidden):
        residual = self.projections[layer](features)
        # First 8x10 patches are head camera, last 4x10 are wrists.
        residual = F.pad(residual, (0, 0, 0, 40))
        return (hidden.unflatten(1, (-1, 120)) + residual[:, None]).flatten(1, 2)
