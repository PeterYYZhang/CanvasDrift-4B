"""Step-local probe reuse; no hidden-state cache survives a canvas update."""
import torch
from canvasdrift_common.tiling import View
from canvasdriftv4.structure_gate import filter_bank


@torch.no_grad()
def filter_with_reuse(pipe,banks,reference,cfg):
    """Same gate, same probes; pool both grids once and retain first-iteration features."""
    probe=pipe.features.local
    base_grid=cfg.base_cfg.features.grid
    pool=cfg.local.structure_gate.detail_pool
    detail_grid=cfg.base_cfg.R//pool if pool is not None else None
    grids=[base_grid]+([detail_grid] if detail_grid is not None else [])
    stats={};pipe._reference_feature_cache={}
    if reference.shape[-2:]!=(cfg.base_cfg.side,cfg.base_cfg.side):
        raise ValueError('Structure reference must match current canvas')
    for level,bank in banks.items():
        view=pipe.ops.down_state(reference.detach(),level)
        keys=list(dict.fromkeys((s.row,s.col,s.image.shape[-1]) for s in bank.slots))
        refs={grid:{} for grid in grids}
        chunk=probe.cfg.chunk
        for start in range(0,len(keys),chunk):
            group=keys[start:start+chunk]
            windows=[View(level,r,c,i) for i,(r,c,size) in enumerate(group)]
            crops=torch.stack([view[:,r:r+size,c:c+size] for r,c,size in group])
            values=probe.for_views_grids(crops,level,windows,grids)
            for grid in refs:refs[grid].update(zip(group,values[grid].detach()))
        pipe._reference_feature_cache[level]={(r,c):value for (r,c,size),value in refs[base_grid].items()}
        references=[refs[base_grid][(s.row,s.col,s.image.shape[-1])] for s in bank.slots]
        details=None
        if detail_grid is not None:
            # Candidate order is unchanged by build_slots; the optional anchor is last.
            cached=pipe._candidate_detail_cache[level]
            if len(cached)>len(bank.slots):raise RuntimeError('Candidate detail cache mismatch')
            values=list(cached.unbind(0))
            extra=bank.slots[len(values):]
            if extra:
                windows=[View(level,s.row,s.col,i) for i,s in enumerate(extra)]
                values.extend(probe.for_views_grids(torch.stack([s.image for s in extra]),level,windows,[detail_grid])[detail_grid].detach().unbind(0))
            details=[(f,refs[detail_grid][(s.row,s.col,s.image.shape[-1])]) for s,f in zip(bank.slots,values)]
        stats[level]=filter_bank(bank,references,cfg,details)
    return stats
