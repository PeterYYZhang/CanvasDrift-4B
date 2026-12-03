"""The shared clean latent canvas, average-pooling pyramid, and view crops."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def down(canvas: Tensor, level: int) -> Tensor:
    """Average-pool CHW/BCHW by 2**level, retaining gradients to the canvas."""
    if canvas.ndim not in (3, 4):
        raise ValueError("Canvas must be CHW or BCHW")
    if not isinstance(level, int) or level < 0:
        raise ValueError("level must be a nonnegative integer")
    if level == 0:
        return canvas
    factor = 2**level
    if canvas.shape[-2] % factor or canvas.shape[-1] % factor:
        raise ValueError("Canvas dimensions must be divisible by 2**level")
    batched = canvas.unsqueeze(0) if canvas.ndim == 3 else canvas
    pooled = F.avg_pool2d(batched, kernel_size=factor, stride=factor)
    return pooled.squeeze(0) if canvas.ndim == 3 else pooled


def crop_views(canvas: Tensor, views, R: int) -> Tensor:
    """Stack views from a CHW level canvas into [n, channels, R, R]."""
    if canvas.ndim != 3:
        raise ValueError("View crops require a CHW canvas")
    return torch.stack([canvas[:, view.r : view.r + R, view.c : view.c + R] for view in views])
