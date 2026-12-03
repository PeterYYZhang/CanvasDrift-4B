"""Raised-Hann window prior."""
import math
import torch
from torch import Tensor

def window_logw(R: int, win_eps: float, win_strength: float, device) -> Tensor:
    """Separable raised-Hann prior as win_strength*log(w), shape [R,R]."""
    i = torch.arange(R, device=device, dtype=torch.float32)
    hann = 0.5 - 0.5 * torch.cos(2 * math.pi * (i + 0.5) / R)
    w1d = win_eps + (1.0 - win_eps) * hann
    return win_strength * torch.log(torch.outer(w1d, w1d).clamp_min(1e-6))
