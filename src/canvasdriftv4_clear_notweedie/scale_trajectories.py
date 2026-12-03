"""Optional proposal-only noisy trajectories keyed by absolute packed size.

The shared canvas still uses the existing reject/repair and cross-scale update.
These states never initialize that canvas. A scale is seeded from the shared
noisy canvas once, then follows its own *admitted* prediction. When progressive
growth changes its relative level, recompose the same estimated signal/residual
pair at the new corrected time. This is an approximation, not fresh diffusion.
"""
import math
import torch


def scale_time(t, level):
    if not 0 <= t <= 1 or type(level) is not int or level < 0:
        raise ValueError('Invalid scale/time')
    a = 2 ** level
    return t / (a * (1 - t + t / a))


class ScaleTrajectories:
    def __init__(self):
        self.states = {}
        self.sources = {}

    def clear(self):
        self.states.clear()
        self.sources.clear()

    @torch.no_grad()
    def seed_lr(self, state, clean, t):
        if state.shape!=clean.shape or not 0<t<=1:
            raise ValueError('LR trajectory seed requires matching state/clean and positive time')
        key=tuple(state.shape)
        if key in self.states:
            raise RuntimeError('Cannot overwrite an existing proposal trajectory with LR seed')
        self.states[key]=(state.detach().float().clone(),clean.detach().float().clone(),t)
        self.sources[key]='lr_prefix_noisy_state'

    @torch.no_grad()
    def input(self, shared, t):
        key = tuple(shared.shape)
        if key not in self.states:
            return shared, dict(source='shared_first_appearance', source_t=t, retimed=False)
        state, clean, old_t = self.states[key]
        if old_t <= 0:
            raise RuntimeError('Cannot resume a terminal scale trajectory')
        if math.isclose(t, old_t, rel_tol=0, abs_tol=1e-12):
            value = state
        else:
            residual = (state - (1 - old_t) * clean) / old_t
            value = (1 - t) * clean + t * residual
        return value.detach(), dict(source=self.sources.get(key,'previous_same_resolution_admitted_state'),
                                    source_t=old_t, retimed=t != old_t)

    @torch.no_grad()
    def advance(self, state, clean, t, next_t):
        if state.shape != clean.shape or not 0 <= next_t < t <= 1:
            raise ValueError('Scale trajectories require matching tensors and descending times')
        ratio = next_t / t
        target = ratio * state.float() + (1 - ratio) * clean.float()
        self.states[tuple(state.shape)] = (target.detach(), clean.detach().float().clone(), next_t)
        self.sources[tuple(state.shape)]='previous_same_resolution_admitted_state'
        return target
