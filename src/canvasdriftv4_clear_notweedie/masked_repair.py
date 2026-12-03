"""Conditional proposal repair in one high-resolution coordinate system.

This is an experimental flow inpainting trajectory, not a coarse-latent
fallback. Accepted proposal values define the known context; the rejected
region starts from the caller's unchanged noisy state. No noise is sampled.
"""
from collections.abc import Callable, Sequence
import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def repair_mask(accepted2d: torch.Tensor, target_hw: Sequence[int],
                dilate_cells: int) -> torch.Tensor:
    """Return a hard token mask, with ``True`` marking the repair region.

    Dilation happens on the rejection gate's cell grid, before nearest-neighbor
    resizing. No feathering mixes independently predicted latent contours.
    """
    if (not isinstance(accepted2d, torch.Tensor) or accepted2d.ndim != 2
            or accepted2d.dtype != torch.bool or accepted2d.numel() == 0):
        raise ValueError('Accepted cells must be a nonempty bool HxW tensor')
    if (len(target_hw) != 2 or any(type(n) is not int or n <= 0 for n in target_hw)
            or type(dilate_cells) is not int or dilate_cells < 0):
        raise ValueError('Target shape must be positive HxW; dilation must be a nonnegative integer')
    rejected = (~accepted2d).float()[None, None]
    if dilate_cells:
        rejected = F.max_pool2d(rejected, 2 * dilate_cells + 1,
                                stride=1, padding=dilate_cells)
    return F.interpolate(rejected, size=tuple(target_hw), mode='nearest')[0, 0].bool()


def _validated_times(time: float, times: Sequence[float]) -> list[float]:
    if isinstance(time, bool) or not math.isfinite(time) or not 0 < time <= 1:
        raise ValueError('Repair time must lie in (0, 1]')
    if any(isinstance(value, bool) for value in times):
        raise ValueError('Repair schedule must contain numerical flow times')
    values = [float(value) for value in times]
    if (len(values) < 3 or any(not math.isfinite(value) for value in values)
            or not math.isclose(values[0], float(time), rel_tol=1e-7, abs_tol=1e-7)
            or values[-1] != 0.0
            or any(a <= b for a, b in zip(values, values[1:]))):
        raise ValueError('Repair requires at least two predictions on a strictly descending schedule from time to 0')
    # Use the caller's original time exactly, including in the known residual.
    values[0] = float(time)
    if any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError('Repair schedule must be strictly descending')
    return values


@torch.no_grad()
def conditional_repair(
    state: torch.Tensor,
    clean_context: torch.Tensor,
    time: float,
    mask: torch.Tensor,
    times: Sequence[float],
    predict_clean: Callable[[torch.Tensor, float], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    """Denoise rejected content while projecting known context at each time.

    The known residual is inferred once from the original noisy state and the
    same-resolution accepted clean context. It is an estimated residual, not a
    claim of recovered white noise. Only the repair region follows the model's
    Euler update. Known positions are set with ``where`` at the new noise time,
    so at zero time they equal the accepted context exactly.

    At least two model evaluations are required: a single prediction from the
    original state merely reproduces that original clean proposal. The function
    does not mutate inputs, sample randomness, or create an autograd graph.
    A completely rejected image has no known context and is explicitly refused.
    """
    schedule = _validated_times(time, times)
    if (not isinstance(state, torch.Tensor) or not isinstance(clean_context, torch.Tensor)
            or state.ndim not in (3, 4) or state.shape != clean_context.shape
            or state.numel() == 0 or state.device != clean_context.device
            or not state.is_floating_point() or not clean_context.is_floating_point()):
        raise ValueError('Repair state and context must be aligned floating CHW or BCHW tensors')
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.ndim != 2 or tuple(mask.shape) != tuple(state.shape[-2:])
            or mask.device != state.device):
        raise ValueError('Repair mask must be a same-device bool HxW tensor')
    if not bool(torch.isfinite(state).all()) or not bool(torch.isfinite(clean_context).all()):
        raise ValueError('Repair inputs must be finite')
    if bool(mask.all()):
        raise ValueError('All cells rejected: conditional repair requires accepted context')

    context = clean_context.detach().float()
    record = dict(velocity_predictions=0, times=schedule,
                  mask_fraction=float(mask.float().mean()), context_exact_max_error=0.0)
    if not bool(mask.any()):
        return context.clone(), record

    x = state.detach().float().clone()
    residual = (x - (1.0 - float(time)) * context) / float(time)
    if not bool(torch.isfinite(residual).all()):
        raise ValueError('Repair known-context residual overflowed')
    expanded_mask = mask.reshape((1,) * (state.ndim - 2) + tuple(mask.shape))
    known = ~expanded_mask.expand_as(x)
    for u, u_next in zip(schedule, schedule[1:]):
        proposal = predict_clean(x, u)
        if (not isinstance(proposal, torch.Tensor) or proposal.shape != x.shape
                or proposal.device != x.device or not proposal.is_floating_point()
                or not bool(torch.isfinite(proposal).all())):
            raise ValueError('Repair predictor must return an aligned finite clean tensor')
        proposal = proposal.detach().float()
        ratio = u_next / u
        update = ratio * x + (1.0 - ratio) * proposal
        known_state = (1.0 - u_next) * context + u_next * residual
        x = torch.where(expanded_mask, update, known_state)
        if not bool(torch.isfinite(x).all()):
            raise ValueError('Conditional repair produced a nonfinite state')
        record['velocity_predictions'] += 1
        record['context_exact_max_error'] = max(
            record['context_exact_max_error'], float((x[known] - known_state[known]).abs().max()))
    return x.detach(), record
