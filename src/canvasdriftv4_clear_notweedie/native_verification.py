"""Detached semantic verification at the proposal's actual spatial scale."""
from copy import copy
from dataclasses import replace

import torch
import torch.nn.functional as F

from canvasdrift_common.tiling import View
from canvasdriftv4.structure_gate import feature_admission


def native_enabled_for_step(settings, step):
    if type(step) is not int or step < 0:
        raise ValueError('Native verification step must be a nonnegative integer')
    schedule=settings.native_enabled_by_step
    if schedule is not None and step >= len(schedule):
        raise ValueError('Native verification step exceeds its enabled schedule')
    return settings.native_enabled and (schedule is None or schedule[step])


def intersect_native_admission(coarse, native, dilation):
    """Keep prior rejections; expand new conflicts by a configured cell radius."""
    if coarse.ndim!=2 or native.ndim!=2 or type(dilation) is not int or dilation<0:
        raise ValueError('Two admission grids and nonnegative integer dilation are required')
    previous=F.interpolate(coarse.float()[None,None],size=native.shape,mode='nearest')[0,0].bool()
    bad=(~native).float()[None,None]
    if dilation:bad=F.max_pool2d(bad,2*dilation+1,1,dilation)
    return (previous & ~bad[0,0].bool()).detach()


@torch.no_grad()
def verify_native(pipe, candidate, reference, accepted, *, level=0):
    """Probe aligned native windows; these are feature views, never proposals.

    The reference is the current coarsest proposal lifted in latent space.
    Same prompt/noise/coordinates are used in both views. Only the feature tap
    changes; neither denoising time nor the shared noisy canvas is modified.
    """
    cfg=pipe.cfg;s=cfg.coarse_rejection;probe=pipe.features.local
    if type(level) is not int or level<0:
        raise ValueError('Native verification level must be a nonnegative integer')
    if candidate.shape!=reference.shape or candidate.ndim!=3:
        raise ValueError('Native verification needs aligned packed latent canvases')
    thresholds=getattr(s,'native_centered_min_cosine_by_level',None)
    if thresholds is not None and level>=len(thresholds):
        raise ValueError('Missing native centered threshold for probe level')
    centered_threshold=s.native_centered_min_cosine if thresholds is None else thresholds[level]
    side=candidate.shape[-1];window=cfg.base_cfg.R
    if candidate.shape[-2]!=side or side%window:
        raise ValueError('Native feature windows must tile the square proposal')
    grid=window//s.native_cell_pool
    windows=[View(level,row,col,i) for i,(row,col) in enumerate(
        ( (row,col) for row in range(0,side,window) for col in range(0,side,window) ))]
    old_cfg=probe.cfg;before=probe.forward_calls
    features=references=None
    try:
        probe.cfg=replace(old_cfg,grid=grid,chunk=s.native_chunk)
        for start in range(0,len(windows),s.native_chunk):
            views=windows[start:start+s.native_chunk]
            def crops(x):return torch.stack([x[:,v.r:v.r+window,v.c:v.c+window] for v in views])
            f=probe.for_views(crops(candidate),level,views,single_block_index=s.native_single_block)
            r=probe.for_views(crops(reference),level,views,single_block_index=s.native_single_block)
            if features is None:
                shape=(side//s.native_cell_pool,side//s.native_cell_pool,f.shape[-1])
                features=torch.empty(shape,device=candidate.device,dtype=torch.float32)
                references=torch.empty_like(features)
            for v,a,b in zip(views,f,r):
                row,col=v.r//s.native_cell_pool,v.c//s.native_cell_pool
                features[row:row+grid,col:col+grid]=a
                references[row:row+grid,col:col+grid]=b
    finally:
        probe.cfg=old_cfg
    gate=copy(cfg)
    gate.local=replace(cfg.local,structure_gate=replace(cfg.local.structure_gate,
        min_cosine=s.native_min_cosine,centered_min_cosine=centered_threshold))
    diagnostic={}
    native,stats=tolerant_admission(features,references,gate,s.native_tolerance_radius,
        s.native_match_chunk_rows,diagnostics=diagnostic)
    combined=intersect_native_admission(accepted,native,s.native_dilate_cells)
    diagnostic.update(legacy_accepted=accepted.detach(),native_accepted=native.detach(),combined_accepted=combined)
    stats.update(feature_forwards=probe.forward_calls-before,windows=len(windows),probe_level=level,
        single_block=s.native_single_block,cell_pool=s.native_cell_pool,
        min_cosine=s.native_min_cosine,centered_min_cosine=centered_threshold,
        dilate_cells=s.native_dilate_cells,original_rejected_fraction=float((~accepted).float().mean()),
        native_rejected_fraction=float((~native).float().mean()),combined_rejected_fraction=float((~combined).float().mean()))
    return combined,stats,diagnostic


@torch.no_grad()
def tolerant_admission(feature,reference,cfg,radius,chunk_rows=16,*,diagnostics=None):
    if type(radius) is not int or radius<0 or type(chunk_rows) is not int or chunk_rows<1:
        raise ValueError('Nonnegative feature-cell radius and positive chunk_rows required')
    if feature.shape!=reference.shape or feature.ndim!=3:
        raise ValueError('Aligned H,W,D feature grids required')
    if radius==0:return feature_admission(feature,reference,cfg,diagnostics=diagnostics)
    eps=cfg.numerics.norm_eps;s=cfg.local.structure_gate
    f,r=feature.float(),reference.detach().float()
    valid_f=torch.isfinite(f).all(-1)&(f.norm(dim=-1)>eps)
    valid_r=torch.isfinite(r).all(-1)&(r.norm(dim=-1)>eps)
    f=F.normalize(torch.nan_to_num(f),dim=-1,eps=eps)
    r=F.normalize(torch.nan_to_num(r),dim=-1,eps=eps)
    # One common origin for all offsets; never recenter a cropped neighborhood.
    origin=r.mean((0,1),keepdim=True)
    fc,rc=f-origin,r-origin
    directional_f=fc.norm(dim=-1)>eps;directional_r=rc.norm(dim=-1)>eps
    fc=F.normalize(fc,dim=-1,eps=eps);rc=F.normalize(rc,dim=-1,eps=eps)
    h,w=f.shape[:2]
    accepted=torch.zeros((h,w),device=f.device,dtype=torch.bool)
    best=torch.full((h,w),-1.,device=f.device)
    best_raw=torch.full_like(best,-1.)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx*dx+dy*dy>radius*radius:continue
            y0,y1=max(0,-dy),min(h,h-dy);x0,x1=max(0,-dx),min(w,w-dx)
            for start in range(y0,y1,chunk_rows):
                stop=min(start+chunk_rows,y1)
                a=(slice(start,stop),slice(x0,x1));b=(slice(start+dy,stop+dy),slice(x0+dx,x1+dx))
                raw=(f[a]*r[b]).sum(-1);centered=(fc[a]*rc[b]).sum(-1)
                same=(f[a]-r[b]).norm(dim=-1)<=eps
                centered=torch.where(same,torch.ones_like(centered),centered)
                usable=valid_f[a]&valid_r[b]
                raw_ok=usable&(raw>=s.min_cosine)
                centered_ok=(same | ((directional_f[a]&directional_r[b])&(centered>=s.centered_min_cosine))
                             if s.centered_min_cosine is not None else torch.ones_like(usable))
                accepted[a] |= raw_ok&centered_ok
                best[a]=torch.maximum(best[a],torch.where(raw_ok,centered,-torch.ones_like(centered)))
                best_raw[a]=torch.maximum(best_raw[a],torch.where(usable,raw,-torch.ones_like(raw)))
    if diagnostics is not None:
        diagnostics.update(cosine=best_raw,centered_cosine=best,usable=valid_f,accepted=accepted,
                           tolerance_radius_cells=radius)
    stats=dict(tolerance_radius_cells=radius,mean_cosine=float(best_raw.mean()),
               centered_cosine_quantiles=dict(zip(['min','q10','median','q90','max'],
                    torch.quantile(best.flatten(),best.new_tensor([0,.1,.5,.9,1.])).tolist())))
    return accepted,stats
