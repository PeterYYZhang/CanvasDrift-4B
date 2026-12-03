"""Shared feature-space kernel primitives; no optimizer."""
import math
import torch
from torch import Tensor

def _row_softmax(logit: Tensor) -> Tensor:
    """Softmax over dim=1 that maps all-(-inf) rows to all-zeros."""
    finite = torch.isfinite(logit).any(dim=1, keepdim=True)
    safe = torch.where(finite, logit, torch.zeros_like(logit))
    w = torch.softmax(safe, dim=1)
    return torch.where(finite, w, torch.zeros_like(w))


def compute_V(
    x_key: Tensor,  # [N,C] query key features
    ypos_key: Tensor,  # [Mp,C]
    yneg_key: Tensor,  # [Mn,C]
    ypos_val: Tensor,  # [Mp,Cv]
    yneg_val: Tensor,  # [Mn,Cv]
    taus,
    rhos,
    x_pos: Tensor | None = None,  # [N,2] query positions (cell units)
    ypos_pos: Tensor | None = None,  # [Mp,2]
    yneg_pos: Tensor | None = None,  # [Mn,2]
    exclude_self_neg: bool = False,
    cdist_chunk: int = 1024,
    spatial_radius: float | None = None,
    x_val: Tensor | None = None,  # [N,Cv]; defaults to x_key when dimensions match
    diagnostics: dict | None = None,
) -> Tensor:
    """Centered feature attraction minus repulsion, with optional spatial masks.

    A finite ``rho`` uses a hard cell-coordinate radius when supplied. Infinite
    rho remains an explicit global branch. All same-coordinate negative copies
    are excluded when positions are known, including copies from other views.
    With no valid neighbors a branch exerts no force. Radius 0.5 on an
    aligned grid excludes every negative. V3 defaults to radius 1.5 and rho 1
    so distinct adjacent/diagonal cells can repel; same-position copies cannot.
    """
    N = x_key.shape[0]
    Cv = ypos_val.shape[1]
    if x_val is None:
        if x_key.shape[1] != Cv:
            raise ValueError("x_val is required when key and value dimensions differ")
        x_val = x_key
    if x_val.shape != (N, Cv) or yneg_val.shape[1] != Cv:
        raise ValueError("Query, positive and negative values must have matching feature dimensions")
    rhos = tuple(rhos)
    if spatial_radius is not None:
        if isinstance(spatial_radius, bool) or not math.isfinite(spatial_radius) or spatial_radius < 0:
            raise ValueError("spatial_radius must be finite and nonnegative, or None")
        if any(rho is not None and not math.isinf(rho) for rho in rhos):
            if x_pos is None or ypos_pos is None or yneg_pos is None:
                raise ValueError("A finite-rho spatial cutoff requires query, positive and negative positions")
    V = torch.zeros((N, Cv), device=x_key.device, dtype=torch.float32)
    counts = []
    repel_sq = attract_sq = 0.0
    diagnostic_elements = 0

    for s in range(0, N, cdist_chunk):
        sl = slice(s, min(s + cdist_chunk, N))
        xk, xv = x_key[sl], x_val[sl]
        xp = x_pos[sl] if x_pos is not None else None
        dpos = torch.cdist(xk, ypos_key) ** 2
        dneg = torch.cdist(xk, yneg_key) ** 2
        ppos = torch.cdist(xp, ypos_pos) ** 2 if xp is not None and ypos_pos is not None else None
        pneg = torch.cdist(xp, yneg_pos) ** 2 if xp is not None and yneg_pos is not None else None
        same_position = None
        if exclude_self_neg and xp is not None and yneg_pos is not None:
            # Exact coordinate equality avoids cdist roundoff near zero.
            same_position = (xp[:, None, :] == yneg_pos[None, :, :]).all(dim=-1)

        for tau in taus:
            inv = 1.0 / (2.0 * tau * tau)
            for rho in rhos:
                lp = -dpos * inv
                ln = -dneg * inv
                if rho is not None and not math.isinf(rho):
                    rinv = 1.0 / (2.0 * rho * rho)
                    if ppos is not None:
                        lp = lp - ppos * rinv
                    if pneg is not None:
                        ln = ln - pneg * rinv
                    if spatial_radius is not None:
                        radius_sq = spatial_radius * spatial_radius
                        lp = lp.masked_fill(ppos > radius_sq, float("-inf"))
                        ln = ln.masked_fill(pneg > radius_sq, float("-inf"))
                if same_position is not None:
                    ln = ln.masked_fill(same_position, float("-inf"))
                elif exclude_self_neg and yneg_key.shape[0] == N:
                    idx = torch.arange(s, min(s + cdist_chunk, N), device=x_key.device)
                    ln[torch.arange(xk.shape[0], device=x_key.device), idx] = float("-inf")
                Wp = _row_softmax(lp)
                Wn = _row_softmax(ln)
                # Wp@(ypos-x) - Wn@(yneg-x), without an [n,M,Cv] allocation.
                # The centering terms cancel only when both branches have unit mass.
                mass_p = Wp.sum(dim=1, keepdim=True)
                mass_n = Wn.sum(dim=1, keepdim=True)
                weighted_p, weighted_n = Wp @ ypos_val, Wn @ yneg_val
                V[sl] += weighted_p - weighted_n + (mass_n - mass_p) * xv
                if diagnostics is not None:
                    counts.append(torch.isfinite(ln).sum(dim=1))
                    repel_sq += float((weighted_n - mass_n * xv).square().sum())
                    attract_sq += float((weighted_p - mass_p * xv).square().sum())
                    diagnostic_elements += xv.numel()
    if diagnostics is not None:
        n = torch.cat(counts).float()
        diagnostics.update(negative_neighbors_min=int(n.min()),
                           negative_neighbors_mean=float(n.mean()),
                           queries_without_negatives=int((n == 0).sum()),
                           repulsion_rms=math.sqrt(repel_sq / diagnostic_elements),
                           attraction_rms=math.sqrt(attract_sq / diagnostic_elements))
    return V
