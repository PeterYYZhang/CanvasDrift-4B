"""Smooth physical-grid state and displacement operators."""

import math
import torch
import torch.nn.functional as F
from .latent import _batched, _restore


def gaussian(x, sigma, truncate=3.0):
    if sigma == 0:
        return x
    x, unbatched = _batched(x)
    radius = math.ceil(truncate * sigma)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (t / sigma).square())
    kernel = kernel / kernel.sum()

    def indices(n):
        i = torch.arange(-radius, n + radius, device=x.device) % (2 * n)
        return torch.where(i < n, i, 2 * n - 1 - i)

    channels = x.shape[1]
    x = F.conv2d(
        x.index_select(-1, indices(x.shape[-1])),
        kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1),
        groups=channels,
    )
    x = F.conv2d(
        x.index_select(-2, indices(x.shape[-2])),
        kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1),
        groups=channels,
    )
    return _restore(x, unbatched)


def physical_down(x, factor, sigma_factor=0.5, truncate=3.0):
    if factor == 1:
        return x
    x, unbatched = _batched(x)
    return _restore(F.avg_pool2d(gaussian(x, sigma_factor * factor, truncate), factor), unbatched)


def physical_up(x, factor, sigma_factor=0.5, truncate=3.0):
    if factor == 1:
        return x
    return gaussian(
        x.repeat_interleave(factor, -2).repeat_interleave(factor, -1), sigma_factor * factor, truncate
    )


class ScaleOperators:
    def __init__(self, ae, cfg):
        self.ae, self.cfg = ae, cfg
        self.sigma_factor = cfg.sigma_factor

    def unpack(self, x):
        x, unbatched = _batched(x)
        return _restore(F.pixel_shuffle(x, 2), unbatched)

    def pack(self, x):
        x, unbatched = _batched(x)
        return _restore(F.pixel_unshuffle(x, 2), unbatched)

    def std(self, x):
        # Reuse the VAE's affine inverse, including phase-specific BN epsilon.
        dummy = torch.zeros((1, x.shape[-3], 1, 1), device=x.device, dtype=x.dtype)
        scale = self.ae.inv_normalize(dummy + 1) - self.ae.inv_normalize(dummy)
        return scale[0] if x.ndim == 3 else scale

    def down_state(self, x, level):
        if level == 0:
            return x
        batched, unbatched = _batched(x.float())
        physical = self.unpack(self.ae.inv_normalize(batched))
        low = physical_down(physical, 2**level, self.sigma_factor, self.cfg.truncate)
        return _restore(self.ae.normalize(self.pack(low)), unbatched)

    def down_delta(self, x, level):
        if level == 0:
            return x
        scale = self.std(x)
        return (
            self.pack(physical_down(self.unpack(x * scale), 2**level, self.sigma_factor, self.cfg.truncate))
            / scale
        )

    def up_delta(self, x, level):
        if level == 0:
            return x
        scale = self.std(x)
        return (
            self.pack(physical_up(self.unpack(x * scale), 2**level, self.sigma_factor, self.cfg.truncate))
            / scale
        )
