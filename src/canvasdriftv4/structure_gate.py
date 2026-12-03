"""Hard admission of local proposals against the current full-view Tweedie.

The reference latent is globally predicted, but its crops are probed in exactly
those candidate windows: same prompt, probe noise, pooling and position IDs.
An absolute cosine cutoff may reject EVERY proposal. No top-k fallback exists.
This is a structural proxy, not a semantic correctness oracle.
"""
from dataclasses import replace
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from canvasdrift_common.tiling import View


@torch.no_grad()
def feature_admission(feature,reference,cfg,min_cosine=None,*,diagnostics=None):
    """Use a shared reference origin; spatial resolution is independent of drift cells."""
    feature=feature.float()
    reference=reference.detach().float()
    cosine=(F.normalize(feature,dim=-1,eps=cfg.numerics.norm_eps)*
            F.normalize(reference,dim=-1,eps=cfg.numerics.norm_eps)).sum(-1)
    usable=(torch.isfinite(feature).all(-1)&torch.isfinite(reference).all(-1)&
            (feature.norm(dim=-1)>cfg.numerics.norm_eps)&
            (reference.norm(dim=-1)>cfg.numerics.norm_eps))
    threshold=cfg.local.structure_gate.min_cosine if min_cosine is None else min_cosine
    allow=(usable & (cosine>=threshold))
    centered_stats={}
    threshold=cfg.local.structure_gate.centered_min_cosine
    centered=None
    identical=directional=None
    if threshold is not None:
        # The shared, large feature component can hide a new object in an
        # otherwise matching wall. Use the SAME reference-derived origin
        # for both grids, so candidate-wide shifts cannot cancel themselves.
        f=F.normalize(feature,dim=-1,eps=cfg.numerics.norm_eps)
        ref=F.normalize(reference,dim=-1,eps=cfg.numerics.norm_eps)
        center=torch.nan_to_num(ref).mean(dim=(0,1),keepdim=True)
        fc,rc=f-center,ref-center
        centered=(F.normalize(fc,dim=-1,eps=cfg.numerics.norm_eps)*
                  F.normalize(rc,dim=-1,eps=cfg.numerics.norm_eps)).sum(-1)
        # Identical constant features have no centered direction, but must
        # still pass. Nonidentical zero-direction pairs fail conservatively.
        identical=(f-ref).norm(dim=-1)<=cfg.numerics.norm_eps
        directional=((fc.norm(dim=-1)>cfg.numerics.norm_eps)&
                     (rc.norm(dim=-1)>cfg.numerics.norm_eps))
        centered=torch.where(identical,torch.ones_like(centered),centered)
        allow &= identical | (directional & (centered>=threshold))
        finite=centered[usable & torch.isfinite(centered)]
        qs=(torch.quantile(finite,centered.new_tensor([0.,.1,.5,.9,1.]))
            if finite.numel() else centered.new_zeros(5))
        centered_stats={'centered_cosine_quantiles':dict(zip(
            ('min','q10','median','q90','max'),qs.tolist()))}
    finite_cosine=cosine[torch.isfinite(cosine)]
    quantiles=(torch.quantile(finite_cosine,cosine.new_tensor([0.,.1,.5,.9,1.]))
               if finite_cosine.numel() else cosine.new_zeros(5))
    stats={'mean_cosine':float(torch.nan_to_num(cosine).mean()),
           'cosine_quantiles':dict(zip(('min','q10','median','q90','max'),quantiles.tolist())),
           **centered_stats}
    if diagnostics is not None:
        # Optional observation only: keep the decision and return interface
        # unchanged. These maps also preserve the zero-direction exceptions
        # needed to replay the exact decision without another model forward.
        diagnostics.update(cosine=cosine.detach(),usable=usable.detach(),
            centered_cosine=None if centered is None else centered.detach(),
            centered_identical=None if identical is None else identical.detach(),
            centered_directional=None if directional is None else directional.detach(),
            accepted=allow.detach())
    return allow,stats


@contextmanager
def probe_grid(probe,grid):
    """Reuse the same model, prompt and fixed noise without changing drift features."""
    original=probe.cfg
    probe.cfg=replace(original,grid=grid)
    try:yield
    finally:probe.cfg=original


@torch.no_grad()
def filter_bank(bank, reference_features, cfg, detail_features=None):
    """Gate candidate AND anchor slots, then rebuild the matched negative prior.

    Every cell touched by a patch must pass. Rejected patch centers are removed
    before distance normalization and both softmaxes. The bank is step-local.
    """
    if len(reference_features)!=len(bank.slots):
        raise ValueError('One aligned reference feature grid is required per slot')
    if detail_features is not None and len(detail_features)!=len(bank.slots):
        raise ValueError("One detail feature pair is required per slot")
    accepted=eligible=0
    slot_stats=[]
    bank.prior_sum.zero_()
    for index,(slot,reference) in enumerate(zip(bank.slots,reference_features)):
        if reference.shape!=slot.feature.shape:
            raise ValueError('Candidate/reference feature grids must match')
        allow,feature_stats=feature_admission(slot.feature,reference,cfg)
        allow=allow.repeat_interleave(bank.cell,0).repeat_interleave(bank.cell,1)
        if detail_features is not None:
            detail,detail_ref=detail_features[index]
            if detail.shape!=detail_ref.shape or detail.ndim!=3 or detail.shape[0]!=detail.shape[1]:
                raise ValueError('Detail candidate/reference grids must be matching square grids')
            size=slot.image.shape[-1]
            if size % detail.shape[0]:raise ValueError('Detail cells must tile the candidate token grid')
            detail_allow,detail_stats=feature_admission(detail,detail_ref,cfg,cfg.local.structure_gate.detail_min_cosine)
            pool=size//detail.shape[0]
            allow &= detail_allow.repeat_interleave(pool,0).repeat_interleave(pool,1)
            feature_stats['detail']=detail_stats
        if allow.shape!=slot.valid.shape:
            raise ValueError('Feature cells must tile the candidate token grid')
        # Replication agrees with patch extraction at actual canvas boundaries.
        # Interior window boundaries remain excluded by the original valid mask.
        radius=bank.patch//2
        if radius:
            bad=F.pad((~allow).float()[None,None],(radius,)*4,mode='replicate')
            allow=F.max_pool2d(bad,bank.patch,stride=1)[0,0]==0
        before=int(slot.valid.sum())
        slot.valid &= allow
        after=int(slot.valid.sum())
        eligible+=before;accepted+=after
        size=slot.image.shape[-1];r,c=slot.row,slot.col
        bank.prior_sum[r:r+size,c:c+size] += slot.prior*slot.valid
        slot_stats.append({'row':r,'col':c,'eligible_patches':before,'accepted_patches':after,
                           **feature_stats})
    bank.structure_stats={
        'min_cosine':cfg.local.structure_gate.min_cosine,
        'centered_min_cosine':cfg.local.structure_gate.centered_min_cosine,
        'detail_pool':cfg.local.structure_gate.detail_pool if detail_features is not None else None,
        'update_taper_tokens':cfg.local.structure_gate.update_taper_tokens,
        'detail_min_cosine':cfg.local.structure_gate.detail_min_cosine,
        'eligible_patches':eligible,'accepted_patches':accepted,
        'rejected_fraction':1-accepted/max(eligible,1),
        'paused_fraction':float((bank.prior_sum<=0).float().mean()),
        'slots':slot_stats,
    }
    return bank.structure_stats


@torch.no_grad()
def filter_banks(banks,reference,ops,probe,cfg):
    """Probe reference crops once per step; reuse identical anchor/window crops."""
    if reference.shape[-2:]!=(cfg.base_cfg.side,cfg.base_cfg.side):
        raise ValueError('Structure reference must be the full current-step Tweedie')
    stats={}
    for level,bank in banks.items():
        view=ops.down_state(reference.detach(),level)
        cache={}
        keys=list(dict.fromkeys((s.row,s.col,s.image.shape[-1]) for s in bank.slots))
        chunk=cfg.base_cfg.features.chunk
        for start in range(0,len(keys),chunk):
            group=keys[start:start+chunk]
            windows=[View(level,r,c,i) for i,(r,c,size) in enumerate(group)]
            crops=torch.stack([view[:,r:r+size,c:c+size] for r,c,size in group])
            values=probe.for_views(crops,level,windows).detach()
            cache.update(zip(group,values))
        detail_features=None
        pool=cfg.local.structure_gate.detail_pool
        if pool is not None:
            detail_refs={};detail_candidates=[]
            # Each reference crop and candidate uses exactly the existing probe
            # noise, local IDs and prompt. Only spatial pooling is finer.
            with probe_grid(probe,cfg.base_cfg.R//pool):
                for start in range(0,len(keys),chunk):
                    group=keys[start:start+chunk]
                    windows=[View(level,r,c,i) for i,(r,c,size) in enumerate(group)]
                    crops=torch.stack([view[:,r:r+size,c:c+size] for r,c,size in group])
                    detail_refs.update(zip(group,probe.for_views(crops,level,windows).detach()))
                for start in range(0,len(bank.slots),chunk):
                    group=bank.slots[start:start+chunk]
                    windows=[View(level,s.row,s.col,i) for i,s in enumerate(group)]
                    values=probe.for_views(torch.stack([s.image for s in group]),level,windows).detach()
                    detail_candidates.extend(values.unbind(0))
            detail_features=[(f,detail_refs[(s.row,s.col,s.image.shape[-1])])
                             for s,f in zip(bank.slots,detail_candidates)]
        references=[cache[(s.row,s.col,s.image.shape[-1])] for s in bank.slots]
        stats[level]=(filter_bank(bank,references,cfg) if detail_features is None else
                      filter_bank(bank,references,cfg,detail_features))
    return stats


@torch.no_grad()
def mask_combined_update(delta,banks):
    """Stop smooth cross-scale interpolation leaking into all-rejected regions.

    A token can still update from an accepted coarse-scale proposal even when
    the finest scale abstains. If every scale abstains, local displacement is
    exactly zero. This mask does not disable a separate global-gradient update.
    """
    support=torch.zeros(delta.shape[-2:],device=delta.device,dtype=torch.bool)
    for bank in banks.values():
        mask=F.interpolate((bank.prior_sum>0).float()[None,None],
                           size=delta.shape[-2:],mode='nearest')[0,0].bool()
        support |= mask
    return delta*support[None]


@torch.no_grad()
def taper_local_update(delta,bank,tokens):
    """Taper on the ACCEPTED side only; no update leaks into rejected positions.

    Multiplying the complete attractive-minus-repulsive displacement preserves
    its zero-field equilibrium. No candidate priors or individual forces change.
    """
    if tokens==0:return delta
    support=(bank.prior_sum>0).to(delta.dtype)
    smooth=F.avg_pool2d(F.pad(support[None,None],(tokens,)*4,mode='replicate'),
                        2*tokens+1,stride=1)[0,0]
    return delta*(support*smooth)[None]
