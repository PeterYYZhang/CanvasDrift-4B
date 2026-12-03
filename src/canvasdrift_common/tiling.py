"""View tiling over the multi-scale canvas (spec 4.1.2 / 4.1.3).

A view ``v = (level, r, c)`` crops an RxR window from the level-``l`` image
``X_l``. Positions are multiples of the latent ``cell`` (8 by default), always include 0 and H-R, and
are laid out so neighbouring positions are at most ``stride <= R`` apart, which
guarantees every latent position is covered by at least one view. A random per-step shift
jitters the grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class View:
    level: int  # l
    r: int  # row offset in level space (multiple of cell)
    c: int  # col offset in level space
    idx: int  # index within this level


def level_size(zoom: int, base_res: int, level: int) -> int:
    """H_l = zoom * base_res / 2**l."""
    return (zoom * base_res) // (2**level)


def _stride_overlap(H: int, R: int) -> int:
    overlap = 0.5 if H == 2 * R else 0.25
    return int(round(R * (1.0 - overlap)))


def choose_shift(stride: int, cell: int, gen: torch.Generator | None) -> int:
    """Random shift in {0, cell, ..., stride-cell}."""
    n_choices = max(1, stride // cell)
    if gen is None or n_choices == 1:
        return 0
    j = int(torch.randint(0, n_choices, (1,), generator=gen, device=gen.device).item())
    return j * cell


def view_positions_1d(H: int, R: int, cell: int, shift: int) -> list[int]:
    """1D position set along one axis (spec 4.1.2)."""
    if H <= R:
        return [0]
    stride = _stride_overlap(H, R)
    raw = [0]
    m = 0
    while shift + m * stride <= H - R:
        raw.append(shift + m * stride)
        m += 1
    raw.append(H - R)
    snapped = sorted({min(max(int(round(p / cell)) * cell, 0), H - R) for p in raw})
    return snapped


def make_views(
    level: int,
    zoom: int,
    base_res: int,
    cell: int,
    gen: torch.Generator | None = None,
) -> list[View]:
    """All views at ``level`` for one HR timestep (random shift from ``gen``)."""
    H = level_size(zoom, base_res, level)
    R = base_res
    if H <= R:
        rows = cols = [0]
    else:
        stride = _stride_overlap(H, R)
        shift_r = choose_shift(stride, cell, gen)
        shift_c = choose_shift(stride, cell, gen)
        rows = view_positions_1d(H, R, cell, shift_r)
        cols = view_positions_1d(H, R, cell, shift_c)
    views: list[View] = []
    idx = 0
    for r in rows:
        for c in cols:
            views.append(View(level=level, r=r, c=c, idx=idx))
            idx += 1
    return views
