"""CLEAR proposals conditioned on the carried clean canvas, without a full reference pass."""
from .config import Config, load_config
from .pipeline import ClearNoTweedie


def make_pipeline(cfg, device='cuda', **kwargs):
    if cfg.image_reference.enabled:
        from .reference_image import ReferenceImagePipeline
        return ReferenceImagePipeline(cfg,device,**kwargs)
    if cfg.aspect_ratio[0]!=cfg.aspect_ratio[1]:
        from .rectangular import RectangularClearPipeline
        return RectangularClearPipeline(cfg,device,**kwargs)
    if cfg.multiscale_prediction.enabled:
        from .multiscale import MultiscaleClearPipeline
        return MultiscaleClearPipeline(cfg,device,**kwargs)
    if cfg.native_candidate.enabled:
        from .native_reference import NativeRGBCandidatePipeline
        return NativeRGBCandidatePipeline(cfg,device,**kwargs)
    return ClearNoTweedie(cfg, device, **kwargs)
