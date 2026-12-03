"""Stronger parent-conditioned proposals without advancing the sampler."""
import math
import torch


def retry_enabled_for_step(settings, step):
    if type(step) is not int or step < 0:
        raise ValueError('Retry step must be a nonnegative integer')
    schedule = settings.retry_enabled_by_step
    if schedule is not None and step >= len(schedule):
        raise ValueError('Retry step exceeds its enabled schedule')
    return settings.retry_enabled and (schedule is None or schedule[step])


@torch.no_grad()
def retry_input(z, previous_clean, parent_clean, t, gain):
    """Keep the ORIGINAL estimated residual; replace its structural carrier.

    This is a proposal heuristic, not an exact flow step. Defining the residual
    against parent_clean instead would cancel the new condition at gain=1.
    """
    if (z.shape != previous_clean.shape or z.shape != parent_clean.shape
            or not math.isfinite(t) or not 0 < t <= 1
            or not math.isfinite(gain) or gain < 1):
        raise ValueError('Retry needs aligned states, positive time and gain >= 1')
    z, previous_clean, parent_clean = z.float(), previous_clean.float(), parent_clean.float()
    residual = (z - (1 - t) * previous_clean) / t
    s = t / (t + gain * (1 - t))
    return ((1 - s) * parent_clean + s * residual).detach(), float(s)
