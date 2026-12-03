"""One deterministic cross-scale update, without local patch drift."""
import math
import torch
from canvasdriftv4.combine import combine_scales


@torch.no_grad()
def coordinate_targets(state, targets, ops, weights):
    """Targets already live at t_next. Return the next state, not a clean estimate.

    State downsampling is affine; displacement downsampling must use down_delta.
    No eta, kernel, feature probe, iterative solver or second Euler step is used.
    """
    if sorted(targets) != list(range(len(targets))) or not targets:
        raise ValueError('Targets need contiguous scales starting at zero')
    if (len(weights) != len(targets) or weights[0] <= 0
            or any(not math.isfinite(w) or w < 0 for w in weights)):
        raise ValueError('One weight per scale and positive fine weight are required')
    current = state.detach().float()
    displacements = {}
    for level, target in targets.items():
        view = ops.down_state(current, level)
        if target.shape != view.shape:
            raise ValueError('Target and current scale shapes differ')
        displacements[level] = target.detach().float() - view
    delta, gammas = combine_scales(displacements, weights, torch.zeros_like(current[0]), ops, 0.)
    result = current + delta
    # Exact single-scale limit, avoiding subtract/add cancellation rounding.
    if all(weight == 0 for weight in weights[1:]):
        result = targets[0].detach().float().clone()
    if not torch.isfinite(result).all():
        raise RuntimeError('Non-finite cross-scale result')
    return result, dict(initialization='current_noisy_state',local_drift_iterations=0,
                        combination_passes=1,step_size=1.,scale_weights=list(weights),
                        scale_displacement_norms={l:float(v.norm()) for l,v in displacements.items()},
                        gammas=gammas,displacement_norm=float((result-current).norm()))
