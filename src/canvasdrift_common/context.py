"""Larger velocity context with unchanged core views and local position IDs."""
from __future__ import annotations

import torch


def context_layout(views, core: int, side: int, requested: int | str | None):
    """Return context side and ordered groups of (core index, offset row, col).

    requested is in packed tokens here. Shift boundary contexts inwards rather
    than padding; equal bounds share a single prediction, in first-view order.
    """
    size = side if requested == "full" else min(side, core if requested is None else requested)
    if not core <= size <= side:
        raise ValueError("Context must contain the core and fit inside the level")
    groups = {}
    margin = (size - core) // 2
    for index, view in enumerate(views):
        if not (0 <= view.r <= side - core and 0 <= view.c <= side - core):
            raise ValueError("Core lies outside the level canvas")
        top = min(max(view.r - margin, 0), side - size)
        left = min(max(view.c - margin, 0), side - size)
        groups.setdefault((top, left), []).append((index, view.r - top, view.c - left))
    return size, groups


@torch.no_grad()
def predict_context_candidates(x_level, model_time, views, core, requested, predict):
    """Predict each unique context at batch one; retain only cropped clean cores.

    Input has already received the level's noise/time correction. No resize,
    noise draw, padding, schedule change or cross-step cache occurs here.
    """
    side = x_level.shape[-1]
    if x_level.ndim != 3 or x_level.shape[-2] != side:
        raise ValueError("Expected a square CHW level canvas")
    size, groups = context_layout(views, core, side, requested)
    outputs = [None] * len(views)
    for (top, left), members in groups.items():
        region = x_level[:, top:top + size, left:left + size][None]
        velocity = predict(region, model_time).float()
        if velocity.shape != region.shape or not torch.isfinite(velocity).all():
            raise RuntimeError("Invalid expanded-context velocity")
        clean = region[0] - model_time * velocity[0]
        for index, row, col in members:
            # Clone only the core, so a slice cannot retain the full context.
            outputs[index] = clean[:, row:row + core, col:col + core].clone()
        del velocity, clean
    return torch.stack(outputs).detach(), size, len(groups)
