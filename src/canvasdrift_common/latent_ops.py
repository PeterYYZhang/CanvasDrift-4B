"""Numerical operations for CanvasDrift along a continuous latent flow.

All spatial operations accept CHW and BCHW normalized, packed latents. These
helpers do not cast tensors: the caller keeps the optimization state in fp32.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def _batched(x: Tensor) -> tuple[Tensor, bool]:
    if x.ndim == 3:
        return x.unsqueeze(0), True
    if x.ndim == 4:
        return x, False
    raise ValueError(f"Expected CHW or BCHW latent, got shape {tuple(x.shape)}")


def _restore(x: Tensor, unbatched: bool) -> Tensor:
    return x.squeeze(0) if unbatched else x


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _factor(level: int) -> int:
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError("level must be a nonnegative integer")
    return 2**level


def _time(t: float, *, positive: bool = False) -> float:
    t = float(t)
    if not math.isfinite(t) or not 0 <= t <= 1 or (positive and t == 0):
        raise ValueError("Flow time must be in (0, 1]" if positive else "Flow time must be in [0, 1]")
    return t


def _down(x: Tensor, factor: int) -> Tensor:
    x, unbatched = _batched(x)
    if x.shape[-2] % factor or x.shape[-1] % factor:
        raise ValueError("Latent height and width must be divisible by the downsampling factor")
    result = x if factor == 1 else F.avg_pool2d(x, factor, factor)
    return _restore(result, unbatched)


def _repeat(x: Tensor, factor: int) -> Tensor:
    return x.repeat_interleave(factor, dim=-2).repeat_interleave(factor, dim=-1)


def split_flow_state(z: Tensor, t: float, v: Tensor) -> tuple[Tensor, Tensor]:
    """Decompose a state with the most recent velocity; no extra model call."""
    t = _time(t)
    if z.shape != v.shape:
        raise ValueError("State and velocity must have the same shape")
    return z - t * v, z + (1 - t) * v


def resize_clean_latent(clean: Tensor, zoom: int, ae, mode: str = "physical_bilinear") -> Tensor:
    """Resize clean signal using physical or phase-preserving interpolation.

    ``physical_bilinear`` (the compatibility default) reverses BN, unpacks the
    spatial phases, resizes the physical latent grid, then repacks and normalizes.
    ``packed_bilinear`` resizes each normalized packed channel independently,
    preserving its phase identity. Per-channel affine BN commutes with this
    interpolation, so packed mode needs no inverse or forward normalization.
    ``packed_nearest`` repeats complete packed token vectors without mixing
    neighbors; it is an opt-in signal-only control, not a noise/timestep change.
    ``ae.ps`` supplies optional packing factors (default 2x2). No VAE encode or
    decode is invoked by either mode.
    """
    if mode not in ("physical_bilinear", "packed_bilinear", "packed_nearest"):
        raise ValueError("Signal lift mode must be physical_bilinear, packed_bilinear or packed_nearest")
    zoom = _positive_int(zoom, "zoom")
    clean, unbatched = _batched(clean)
    ph, pw = getattr(ae, "ps", (2, 2))
    _positive_int(ph, "packing height")
    _positive_int(pw, "packing width")
    b, channels, h, w = clean.shape
    if channels % (ph * pw):
        raise ValueError("Latent channels must be divisible by the packing area")
    if zoom == 1:
        return _restore(clean, unbatched)
    if mode == "packed_nearest":
        return _restore(F.interpolate(clean, scale_factor=zoom, mode="nearest"), unbatched)
    if mode == "packed_bilinear":
        resized = F.interpolate(clean, scale_factor=zoom, mode="bilinear", align_corners=False)
        return _restore(resized, unbatched)
    unpacked = ae.inv_normalize(clean)
    unpacked = unpacked.reshape(b, channels // (ph * pw), ph, pw, h, w)
    unpacked = unpacked.permute(0, 1, 4, 2, 5, 3).reshape(b, channels // (ph * pw), h * ph, w * pw)
    unpacked = F.interpolate(unpacked, scale_factor=zoom, mode="bilinear", align_corners=False)
    packed = unpacked.reshape(b, channels // (ph * pw), h * zoom, ph, w * zoom, pw)
    packed = packed.permute(0, 1, 3, 5, 2, 4).reshape(b, channels, h * zoom, w * zoom)
    return _restore(ae.normalize(packed), unbatched)


def _lift_noise_grid(noise_lr: Tensor, eta_hr: Tensor, zoom: int) -> Tensor:
    """Orthonormal low-frequency injection plus independent detail coefficients."""
    return _repeat(noise_lr, zoom) / zoom + eta_hr - _repeat(_down(eta_hr, zoom), zoom)


def lift_noise(
    noise_lr: Tensor, eta_hr: Tensor, zoom: int, *, space: str = "packed",
) -> Tensor:
    """Preserve LR noise coefficients and fill independent HR coefficients.

    ``packed`` retains the original 128-channel token-grid behavior. ``physical``
    first permutes normalized packed channels onto the VAE's 32-channel spatial
    grid, applies the same orthogonal lift, then repacks. This is only a spatial
    permutation: noise is already whitened, so no BN inverse or scale is applied.

    For independent standard Gaussian inputs both variants have identity output
    covariance. The orthonormal block downsampling operator in the selected space
    recovers ``noise_lr``. With a model-estimated LR residual only coefficient
    preservation is exact; that residual need not have identity covariance.
    """
    zoom = _positive_int(zoom, "zoom")
    _batched(noise_lr)
    _batched(eta_hr)
    expected = (*noise_lr.shape[:-2], noise_lr.shape[-2] * zoom, noise_lr.shape[-1] * zoom)
    if eta_hr.shape != expected:
        raise ValueError(f"Expected HR noise shape {expected}, got {tuple(eta_hr.shape)}")
    if space not in ("packed", "physical"):
        raise ValueError("noise lift space must be 'packed' or 'physical'")
    if space == "packed":
        return _lift_noise_grid(noise_lr, eta_hr, zoom)
    if noise_lr.shape[-3] % 4:
        raise ValueError("Physical noise lifting requires channels divisible by the 2x2 packing area")
    low, unbatched = _batched(noise_lr)
    high, _ = _batched(eta_hr)
    # pixel_shuffle/unshuffle are exact inverse permutations for (c, phase_h,
    # phase_w) channel packing, matching the VAE without changing amplitudes.
    low = F.pixel_shuffle(low, 2)
    high = F.pixel_shuffle(high, 2)
    lifted = _lift_noise_grid(low, high, zoom)
    return _restore(F.pixel_unshuffle(lifted, 2), unbatched)


def noise_down(noise: Tensor, level: int) -> Tensor:
    """Downsample a fixed probe-noise field while preserving white-noise variance."""
    factor = _factor(level)
    return factor * _down(noise, factor)


def corrected_view(z: Tensor, level: int, t: float) -> tuple[Tensor, float]:
    """Pool a noisy flow state and correct its amplitude and model timestep."""
    factor = _factor(level)
    t = _time(t)
    amplitude = 1 - t + t / factor
    model_time = t / (factor * amplitude)
    return _down(z, factor) / amplitude, model_time


def consensus_step(z: Tensor, clean: Tensor, t: float, t_next: float) -> Tensor:
    """Advance the shared state using the optimized clean consensus prediction."""
    t = _time(t, positive=True)
    t_next = _time(t_next)
    if t_next > t:
        raise ValueError("t_next must not exceed the current time")
    if z.shape != clean.shape:
        raise ValueError("State and clean prediction must have the same shape")
    ratio = t_next / t
    return ratio * z + (1 - ratio) * clean


def resample_weights(values: Sequence[float], count: int) -> list[float]:
    """Piecewise-linear interpolation at uniformly spaced source-index positions."""
    count = _positive_int(count, "count")
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Interpolation values must be a nonempty finite sequence")
    if count == 1:
        return values[:1]
    if len(values) == 1:
        return values * count
    result = []
    for i in range(count):
        position = i * (len(values) - 1) / (count - 1)
        left = min(math.floor(position), len(values) - 2)
        frac = position - left
        result.append((1 - frac) * values[left] + frac * values[left + 1])
    # Preserve boundary values exactly, including zero at the end of a schedule.
    result[0], result[-1] = values[0], values[-1]
    return result


def hr_schedule(native_timesteps: Sequence[float], lr_steps: int, hr_steps: int) -> list[float]:
    """Resample the native tail after LR steps; never restart or re-noise it."""
    values = [float(value) for value in native_timesteps]
    if len(values) < 2 or not all(math.isfinite(value) for value in values):
        raise ValueError("Native timesteps must contain at least two finite values")
    # The native float32 SNR shift can return 0.99999994 at t=1 for
    # small windows. Accept only endpoint roundoff, not a truncated schedule.
    if math.isclose(values[0], 1.0, rel_tol=0.0, abs_tol=1e-7):
        values[0] = 1.0
    if values[0] != 1 or values[-1] != 0 or any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError("Native timesteps must strictly descend from 1 to 0")
    if isinstance(lr_steps, bool) or not isinstance(lr_steps, int) or not 0 <= lr_steps < len(values) - 1:
        raise ValueError("lr_steps must leave a positive-time state for HR sampling")
    hr_steps = _positive_int(hr_steps, "hr_steps")
    return resample_weights(values[lr_steps:], hr_steps + 1)
