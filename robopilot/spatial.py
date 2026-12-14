"""RoboDojo slot layout and masked flow loss. All layout decisions are static."""
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

PATHS = 9
CHANNELS = PATHS + 2
RGB = 48
PACKED = 4 * CHANNELS
WORLD = RGB + PACKED
STATIC = ("entity_present", "entity_plans", "entity_paths", "point_present",
          "entity_types", "reference_entities", "reference_present", "reference_ids")


def fold(x: Tensor) -> Tensor:
    """B,C,T,H,W -> B,4C,T,H/2,W/2. Include all four mask bits per cell."""
    b, c, t, h, w = x.shape
    y = F.pixel_unshuffle(x.transpose(1, 2).reshape(b*t, c, h, w).float(), 2)
    return y.reshape(b, t, 4*c, h//2, w//2).transpose(1, 2).to(x.dtype)


def unfold(x: Tensor) -> Tensor:
    b, c, t, h, w = x.shape
    y = F.pixel_shuffle(x.transpose(1, 2).reshape(b*t, c, h, w).float(), 2)
    return y.reshape(b, t, c//4, 2*h, 2*w).transpose(1, 2).to(x.dtype)


@dataclass
class Layout:
    left_count: Tensor
    slots: Tensor       # [B,2,K], zero-based destination for each actual segment
    support: Tensor     # [B,44,1,24,20], determined entirely at plan issue

    @classmethod
    def from_present(cls, present: Tensor):
        b, arms, k = present.shape
        if arms != 2 or not 1 <= k <= PATHS or present.dtype != torch.bool:
            raise ValueError("Expected bool entity_present [B,2,K], 1 <= K <= 9")
        counts = present.sum(-1)
        if (counts.sum(1) > PATHS).any():
            raise ValueError("More than nine segments across arms. Split at publication, never truncate.")
        i = torch.arange(PATHS, device=present.device)
        if not torch.equal(present, i[:k] < counts[..., None]):
            raise ValueError("Segments must be left-aligned before assigning output slots")
        slots = torch.stack((i[:k], PATHS-1-i[:k])).expand(b, -1, -1)
        occupied = (i < counts[:, :1]) | (PATHS-1-i < counts[:, 1:])
        active = torch.cat((occupied, counts > 0), dim=1).repeat_interleave(4, dim=1)
        head = torch.arange(24, device=present.device) < 16
        support = active[:, :, None, None, None] & head[None, None, None, :, None]
        return cls(counts[:, :1], slots, support.expand(-1, -1, 1, -1, 20))

    def pack(self, x: Tensor) -> Tensor:
        """V3.5 [B,T,arm,K+1,H,W] -> [B,44,T,24,20], same permutation for valid."""
        b, _, k = self.slots.shape
        if x.shape != (b, 2, 2, k+1, 48, 40):
            raise ValueError(f"Unexpected V3.5 target shape {tuple(x.shape)} for K={k}")
        # Only occupied destinations are read. Opposite-arm padding must never
        # overwrite a valid slot, even when another sample sets the batch width.
        present = self.support[:, :4*PATHS:4, 0, 0, 0]
        j = torch.arange(PATHS, device=x.device)
        # Derive arm-local lengths from *static* counts, not future label values.
        left = self.left_count
        src = torch.where(j < left, j, k+1+PATHS-1-j)
        src = torch.where(present, src, 0)
        src = torch.cat((src, src.new_tensor([k, 2*k+1]).expand(b, -1)), dim=1)
        values = x.flatten(2, 3).transpose(1, 2)
        out = values[torch.arange(b, device=x.device)[:, None], src]
        return fold(out).masked_fill(~self.support, 0)


def masked_flow_loss(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Equal per-element weights over all valid future slots in this batch."""
    if pred.shape != target.shape or pred.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("GPM prediction, target and boolean supervision mask must match")
    diff = (pred.float() - target.float()).masked_fill(~valid, 0)
    return diff.square().sum() / valid.sum().clamp_min(1)
