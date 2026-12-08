"""Sub-patch raster conditioning derived only from the actual PATH input."""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from wan_v2_spatial import zero_proj


class HeatmapInputs(NamedTuple):
    path_rows: torch.Tensor
    patches: torch.Tensor


@torch.no_grad()
def rasterize(path, sigma_px):
    """Draw Gaussian distance to the continuous input polyline, in pixel coordinates."""
    if path.ndim != 3 or path.shape[1:] != (32, 6):
        raise ValueError("expected PATH features [P,32,6]")
    if len(path) == 0:
        return torch.empty((0, 3, 128, 128), device=path.device, dtype=torch.float32)
    uv = path[..., :2].float() * 127
    axis = torch.arange(128, device=path.device, dtype=torch.float32)
    x = axis[None, None, None, :]
    y = axis[None, None, :, None]
    nearest = uv.new_full((len(uv), 128, 128), float("inf"))
    # Chunk the 31 segments to keep the temporary pixel grid small.
    for head, tail in zip(uv[:, :-1].split(8, dim=1), uv[:, 1:].split(8, dim=1), strict=True):
        dx = x - head[..., 0, None, None]
        dy = y - head[..., 1, None, None]
        vx, vy = (tail - head).unbind(-1)
        vx, vy = vx[..., None, None], vy[..., None, None]
        along = (dx * vx + dy * vy) / (vx.square() + vy.square()).clamp_min(1e-12)
        along = along.clamp(0, 1)
        distance = (dx - along * vx).square() + (dy - along * vy).square()
        nearest = torch.minimum(nearest, distance.amin(dim=1))
    endpoints = uv[:, [0, -1]]
    endpoint_distance = ((x - endpoints[..., 0, None, None]).square()
                         + (y - endpoints[..., 1, None, None]).square())
    distance = torch.cat((nearest[:, None], endpoint_distance), dim=1)
    return torch.exp(distance * (-0.5 / sigma_px**2))


def pack_heatmaps(maps):
    """Pool 8px cells, retain all 4×4 cells inside each 32px external patch."""
    subpatches = F.avg_pool2d(maps, kernel_size=8, stride=8)
    patch_grid = F.pixel_unshuffle(subpatches, downscale_factor=4)
    return patch_grid.flatten(2).transpose(1, 2).contiguous()


class HeatmapSpatialResidual(nn.Module):
    def __init__(self, sigma_px):
        super().__init__()
        if not 0 < sigma_px:
            raise ValueError("sigma_px must be positive")
        self.sigma_px = sigma_px
        self.encoder = nn.Sequential(nn.Linear(48, 128), nn.SiLU())
        self.projections = nn.ModuleList(zero_proj() for _ in range(15))

    def inject(self, hidden, encoded, path_rows, layer):
        if hidden.shape[1:] != (160, 3072):
            raise ValueError("expected 32 anchor tokens + 4 × 4 × 8 future tokens")
        # Native Wan packs both views in each row: external x=0:4, wrist x=4:8.
        future = hidden[:, 32:].reshape(len(hidden), 4, 4, 8, 3072)
        external = future[:, :, :, :4]
        delta = self.projections[layer](encoded).to(hidden).reshape(len(path_rows), 1, 4, 4, 3072)
        external = external.index_copy(0, path_rows, external.index_select(0, path_rows) + delta)
        future = torch.cat((external, future[:, :, :, 4:]), dim=3)
        return torch.cat((hidden[:, :32], future.flatten(1, 3)), dim=1)
