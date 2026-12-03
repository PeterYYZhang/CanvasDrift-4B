"""CanvasDrift V4-CLEAR: two neighborhood-attention whole-canvas proposals."""
from .config import Config,load_config

def make_pipeline(cfg,device='cuda',**kwargs):
    from .pipeline import CanvasDriftV4Clear
    return CanvasDriftV4Clear(cfg,device,**kwargs)

__all__=['Config','load_config','make_pipeline']
