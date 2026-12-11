"""Spatial RoPE scaling used by the final FLUX.2-klein-4B recipe."""

from contextlib import contextmanager
import math
import torch
from torch import nn


def imax_frequencies(dim, theta, factor, image_tokens, native_side, device):
    if type(dim) is not int or dim <= 0 or dim % 2:
        raise ValueError("I-Max rotary dimensions must be positive and even")
    if type(image_tokens) is not int or image_tokens <= 0 or type(native_side) is not int or native_side <= 0:
        raise ValueError("I-Max needs explicit positive image area and native token side")
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not math.isfinite(factor)
        or factor < 1
    ):
        raise ValueError("I-Max NTK factor must be finite and >= 1")
    exponent = torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim
    scaled = 1.0 / ((theta * factor) ** exponent)
    native = 1.0 / (theta**exponent)
    pi_scale = max(1.0, math.sqrt(image_tokens / native_side**2))
    return torch.maximum(scaled, native / pi_scale)


class IMaxSpatialEmbedND(nn.Module):
    def __init__(self, original, factor, image_tokens, native_side):
        super().__init__()
        self.theta = original.theta
        self.axes_dim = original.axes_dim
        self.dim = getattr(original, "dim", sum(original.axes_dim))
        self.factor = factor
        self.image_tokens = image_tokens
        self.native_side = native_side

    def forward(self, ids):
        from flux2.model import rope

        rotations = []
        for axis, dim in enumerate(self.axes_dim):
            if axis not in (1, 2):
                rotations.append(rope(ids[..., axis], dim, self.theta))
                continue
            omega = imax_frequencies(
                dim, self.theta, self.factor, self.image_tokens, self.native_side, ids.device
            )
            angles = ids[..., axis].double().unsqueeze(-1) * omega
            cosine, sine = angles.cos(), angles.sin()
            rotations.append(
                torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(*angles.shape, 2, 2).float()
            )
        return torch.cat(rotations, dim=-3).unsqueeze(1)


@contextmanager
def spatial_rope(model, factor, image_tokens, native_side):
    """Apply the released spatial NTK factor only during a proposal forward."""
    if factor == 1:
        yield
        return
    original = model.pe_embedder
    try:
        model.pe_embedder = IMaxSpatialEmbedND(original, factor, image_tokens, native_side)
        yield
    finally:
        model.pe_embedder = original
