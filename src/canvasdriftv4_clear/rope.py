"""Scoped RoPE-base multiplier for high-resolution proposal/reference forwards."""
from contextlib import contextmanager
import math


def proposal_ntk(cfg, height, width):
    """Resolve by actual model input size, never by the outer canvas size.

    Packed FLUX.2 tokens span 16 pixels. Rectangular views use their longer side.
    An empty mapping retains the previous scalar configuration exactly.
    """
    return cfg.ntk_by_size.get(max(height,width)*16,cfg.ntk_factor)


def rope_options(cfg,height,width,native_side):
    # Keep the legacy two-argument call unchanged for existing backends.
    if getattr(cfg,'ntk_mode','theta')=='theta':return {}
    return dict(mode=cfg.ntk_mode,image_tokens=height*width,native_side=native_side)


@contextmanager
def chunked_rope(tokens):
    """Bound inference fp32 scratch, retaining the original per-token arithmetic.

    No RoPE coordinates, phases or attention neighborhoods change. Gradient
    paths retain the original implementation; the override is restored on exit.
    """
    if type(tokens) is not int or tokens<0:
        raise ValueError('RoPE token chunk must be a nonnegative integer')
    if not tokens:
        yield
        return
    import torch
    import flux2.model as model_module
    original=model_module.apply_rope
    def apply(q,k,pe):
        if torch.is_grad_enabled() or q.shape[-2]<=tokens:
            return original(q,k,pe)
        if q.shape[-2]!=k.shape[-2] or pe.shape[-4] not in (1,q.shape[-2]):
            return original(q,k,pe)
        qo=torch.empty_like(q,memory_format=torch.contiguous_format)
        ko=torch.empty_like(k,memory_format=torch.contiguous_format)
        for start in range(0,q.shape[-2],tokens):
            stop=min(start+tokens,q.shape[-2])
            phase=pe if pe.shape[-4]==1 else pe[...,start:stop,:,:,:]
            qr,kr=original(q[...,start:stop,:],k[...,start:stop,:],phase)
            qo[...,start:stop,:].copy_(qr);ko[...,start:stop,:].copy_(kr)
        return qo,ko
    model_module.apply_rope=apply
    try:yield
    finally:model_module.apply_rope=original

@contextmanager
def scaled_rope(model, factor, *, mode='theta', image_tokens=None, native_side=64):
    # Same theta-multiplier convention as this repository's trajectorydrift.
    # Only explicitly wrapped prediction paths enter this context; feature probes do not.
    if isinstance(factor,bool) or not isinstance(factor,(int,float)) or not math.isfinite(factor) or factor<=0:
        raise ValueError('clear.ntk_factor must be finite and positive')
    if mode not in ('theta','imax'):
        raise ValueError('Unknown NTK mode')
    if mode=='imax':
        from .imax_rope import IMaxSpatialEmbedND
        if factor<1 or type(image_tokens) is not int or image_tokens<=0 or type(native_side) is not int or native_side<=0:
            raise ValueError('I-Max needs factor >= 1 and explicit image/native token sizes')
        if factor==1:
            yield
            return
        original=model.pe_embedder
        try:
            model.pe_embedder=IMaxSpatialEmbedND(original,factor,image_tokens,native_side)
            yield
        finally:model.pe_embedder=original
        return
    if factor==1:
        yield
        return
    custom_context=getattr(model,'rope_context',None)
    if custom_context is not None:
        with custom_context(factor):
            yield
        return
    embedder=model.pe_embedder
    original=embedder.theta
    try:
        embedder.theta=original*factor
        yield
    finally:
        embedder.theta=original
