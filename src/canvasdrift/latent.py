"""Seeded noise, packed-latent lifting and flow-state arithmetic."""

import hashlib

import torch
import torch.nn.functional as F


def _batched(value):
    if value.ndim == 3:
        return value[None], True
    if value.ndim == 4:
        return value, False
    raise ValueError("Expected a CHW or BCHW latent")


def _restore(value, unbatched):
    return value[0] if unbatched else value


def noise(channels, side, seed, tag, device):
    # Keep the seed tags and hashing of the published inference recipe.
    parts = (seed, "v2", tag)
    payload = "\x1f".join(repr(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    derived = int.from_bytes(digest, "big") & ((1 << 63) - 1)
    generator = torch.Generator(device=device).manual_seed(derived)
    return torch.randn((channels, side, side), generator=generator, device=device, dtype=torch.float32)


def noise_coefficients(value, factor):
    if factor == 1:
        return value
    return factor * F.avg_pool2d(value[None], factor)[0]


def lift_noise(low, high):
    factor = high.shape[-1] // low.shape[-1]
    repeated = low.repeat_interleave(factor, -2).repeat_interleave(factor, -1)
    pooled = F.avg_pool2d(high[None], factor)[0]
    detail = pooled.repeat_interleave(factor, -2).repeat_interleave(factor, -1)
    return repeated / factor + high - detail


def resize_signal(value, side):
    return F.interpolate(value[None], size=(side, side), mode="bilinear", align_corners=False)[0]


def lift_state(state, clean, time, high_noise):
    residual = (state - (1 - time) * clean) / time
    signal = resize_signal(clean, high_noise.shape[-1]).float()
    residual = lift_noise(residual, high_noise)
    return ((1 - time) * signal + time * residual).detach(), signal.detach()


def flow_step(state, clean, time, next_time):
    ratio = next_time / time
    return ratio * state.float() + (1 - ratio) * clean.float()


def effective_clean(state, target, time, next_time):
    if next_time == 0:
        return target.detach()
    ratio = next_time / time
    return ((target.float() - ratio * state.float()) / (1 - ratio)).detach()


def coordinate_targets(state, targets, ops, weights):
    """Reconcile target-time displacements, correcting only residual disagreement."""
    current = state.detach().float()
    displacements = {
        level: target.detach().float() - ops.down_state(current, level) for level, target in targets.items()
    }
    # Tensor weights preserve the arithmetic of the released scale recurrence.
    delta = torch.ones_like(current[0]) * displacements[0]
    fine = weights[0] * torch.ones_like(current[0])
    cumulative = 0.0
    for level in range(1, len(targets)):
        weight = weights[level]
        if weight == 0:
            continue
        cumulative = cumulative + weight
        gamma = weight / (fine + cumulative)
        error = displacements[level] - ops.down_delta(delta, level)
        delta = delta + gamma * ops.up_delta(error, level)
    result = current + delta
    if all(weight == 0 for weight in weights[1:]):
        result = targets[0].detach().float().clone()
    if not torch.isfinite(result).all():
        raise RuntimeError("Cross-scale update produced a non-finite state")
    return result
