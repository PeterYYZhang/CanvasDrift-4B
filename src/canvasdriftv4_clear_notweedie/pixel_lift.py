"""Opt-in RGB signal lifting at resolution boundaries; noise is handled separately.

Decode the existing clean estimate using the standard VAE/display range policy,
resize RGB, then deterministically encode its mean. No denoising prediction,
new noise, global loss, or complete LR denoise is performed here.
"""
from functools import partial

import torch
import torch.nn.functional as F

from canvasdriftv4.runtime import decode_with_policy
from canvasdriftv4.rgb_refine import encode_rgb
from canvasdriftv4.logging_utils import timed
from canvasdriftv4_clear.decode_rows import row_convolutions


def lift_count(cfg):
    if cfg.proposal_input.lift_space!='rgb':
        return 0
    initial=cfg.clear.initial_size or cfg.base_cfg.base_res
    pg=cfg.progressive
    sizes=pg.stage_sizes or [pg.mid_size]*pg.mid_steps+[cfg.output_size]*cfg.hr_steps
    return sum(a<b for a,b in zip([initial]+sizes,sizes))


@torch.no_grad()
def encode_resized_rgb(pipe,rgb,side):
    """Deterministic RGB resize/encode; caller owns decoding and its counter."""
    cfg=pipe.cfg
    pixel_factor=cfg.base_cfg.base_res//cfg.base_cfg.R
    target_size=side*pixel_factor
    resized=F.interpolate(rgb[None].to(pipe.device),size=(target_size,target_size),
                          mode=cfg.proposal_input.rgb_interpolation,align_corners=False)[0]
    context=partial(row_convolutions,cfg.clear.decode_chunk_rows,
                    threshold_elements=cfg.proposal_input.rgb_conv_threshold_elements)
    result=encode_rgb(pipe,resized,convolution_context=context)
    del resized
    pipe.den.model.to(pipe.device)
    if result.shape!=(pipe.den.channels,side,side) or not torch.isfinite(result).all():
        raise RuntimeError('Invalid RGB-lifted latent')
    return result.detach().float()


@torch.no_grad()
def resize_rgb_signal(pipe,clean,side):
    old=clean.shape[-1]
    if side<old:raise ValueError('RGB lifting cannot reduce resolution')
    if side==old:return clean
    cfg=pipe.cfg
    pixel_factor=cfg.base_cfg.base_res//cfg.base_cfg.R
    source_size=old*pixel_factor;target_size=side*pixel_factor
    interpolation=cfg.proposal_input.rgb_interpolation
    before=pipe.den.decode_calls
    with timed(pipe.log,'rgb_signal_lifting',pipe.device,from_size=source_size,to_size=target_size):
        rgb=decode_with_policy(pipe,clean)
        capture=getattr(pipe,'_capture_lift_rgb',None)
        if capture is not None:capture(clean,rgb)
        result=encode_resized_rgb(pipe,rgb,side)
        del rgb
    if pipe.den.decode_calls-before!=1:
        raise RuntimeError('Each RGB lift must decode exactly once')
    pipe.log.setdefault('rgb_lifts',[]).append(dict(
        from_size=source_size,to_size=target_size,interpolation=interpolation,
        decode_calls=1,encode_calls=1,additional_velocity_predictions=0,
        source='current_clean_estimate',complete_low_resolution_denoise=False))
    pipe._report(f'  RGB signal lift {source_size} -> {target_size}; one decode/encode, no extra prediction')
    return result.detach().float()
