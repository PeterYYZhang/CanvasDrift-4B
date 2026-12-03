"""Protect smooth reference regions before proposal crops/features are formed.

This is a conservative detail-admission prior, not a semantic sky detector.
Physical latent structure controls the WHOLE candidate residual, including its
high frequencies. It never mixes independently downsampled noisy states.
"""
import torch
import torch.nn.functional as F
from canvasdriftv4.scale_ops import gaussian

def support_weight(weight,cfg):
    """Grow confident reference structure into a coherent region.

    A foreground patch may have smooth skin/fabric inside a structured object.
    It should receive the complete candidate, not a translucent blend with the
    reference. Only the boundary of the dilated region is feathered. Uniform
    unsupported backgrounds stay exactly zero; this adds no candidate-derived
    seeds and therefore cannot admit a new distant object by its own texture.
    """
    seeds=(weight>=cfg.support_seed_threshold).float()
    r=cfg.support_radius_tokens
    support=F.max_pool2d(seeds[None],2*r+1,stride=1,padding=r)[0] if r else seeds
    if cfg.support_feather_tokens:
        support=gaussian(support,cfg.support_feather_tokens)
    return support.clamp(0,1),float(seeds.mean())


@torch.no_grad()
def guard_candidates(candidates,reference,ae,cfg,eps=1e-6):
    if candidates.ndim!=4 or reference.ndim!=3 or tuple(candidates.shape[1:])!=tuple(reference.shape):
        raise ValueError('Reference guard needs aligned full-resolution clean latents')
    if not cfg.enabled:return candidates,None,{'enabled':False}
    reference=reference.detach().float();candidates=candidates.detach().float()
    # Remove phase-dependent BN normalization before spatial statistics. A
    # single physical-channel scale then makes thresholds dimensionless.
    zero=reference.new_zeros((1,reference.shape[0],1,1))
    std=ae.inv_normalize(zero+1)-ae.inv_normalize(zero)
    scale=std.reshape(1,-1,4,1,1).square().mean(2).sqrt().clamp_min(eps)
    physical=F.pixel_shuffle(ae.inv_normalize(reference[None]),2)/scale
    smooth=gaussian(physical,cfg.prefilter_sigma)
    mean=gaussian(smooth,cfg.context_sigma)
    variance=(gaussian(smooth.square(),cfg.context_sigma)-mean.square()).clamp_min(0)
    structure=variance.mean(1,keepdim=True).sqrt()
    weight=((structure-cfg.structure_low)/(cfg.structure_high-cfg.structure_low)).clamp(0,1)
    weight=weight.square()*(3-2*weight)  # Smooth transition, exact 0/1 plateaus.
    weight=F.avg_pool2d(weight,2)[0]  # one scalar per complete packed token
    seed_fraction=None
    if cfg.mode=='support':weight,seed_fraction=support_weight(weight,cfg)
    residual=candidates-reference[None]
    guarded=reference[None]+weight[None]*residual
    stats={'enabled':True,'mode':cfg.mode,'support_seed_fraction':seed_fraction,
           'mixed_fraction':float(((weight>1e-6)&(weight<1-1e-6)).float().mean()),'weight_mean':float(weight.mean()),
           'reference_only_fraction':float((weight==0).float().mean()),
           'unrestricted_fraction':float((weight==1).float().mean()),
           'raw_residual_rms':float(residual.square().mean().sqrt()),
           'guarded_residual_rms':float((guarded-reference).square().mean().sqrt())}
    return guarded.detach(),weight.detach(),stats
