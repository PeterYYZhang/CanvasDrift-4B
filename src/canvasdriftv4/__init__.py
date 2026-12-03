"""FLUX.2 CanvasDrift V4: local latent drift and global feature drift, no P."""
from .config import Config, load_config

def make_pipeline(cfg, device='cuda', **kwargs):
    from .pipeline import CanvasDriftV4
    return CanvasDriftV4(cfg,device,**kwargs)

__all__=['Config','load_config','make_pipeline']
