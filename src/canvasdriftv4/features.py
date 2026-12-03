"""V3 probes reused unchanged; detached, aligned window-feature aggregation."""
from dataclasses import replace
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from canvasdrift_common.features import FluxCellFeatures
from canvasdrift_common.canvas import crop_views
from canvasdrift_common.windows import window_logw
from canvasdrift_common.tiling import View

def global_attention(image,cfg):
    """Keep Flash active through full-view checkpoint recomputation/backward."""
    if cfg.global_.input_resolution=='full' and image.device.type=='cuda':
        from .progressive import FullViewAttention
        return FullViewAttention()
    return nullcontext()


class Features:
    def __init__(self,den,cfg):
        self.cfg=cfg
        self.local=FluxCellFeatures(den,cfg.base_cfg.features)
        gc=replace(cfg.base_cfg.features,grid=cfg.base_cfg.R//cfg.global_.cell_pool)
        self.global_probe=FluxCellFeatures(den,gc)
    def start_run(self,prompt,noise):
        self.local.start_run(prompt,noise); self.global_probe.start_run(prompt,noise)
    def global_features(self,image):
        b=self.cfg.base_cfg
        level=0 if self.cfg.global_.input_resolution=='full' else b.L
        expected=b.side if level==0 else b.R
        if image.shape[-2:]!=(expected,expected):
            raise ValueError(f'Global {self.cfg.global_.input_resolution} input must be {expected}x{expected} packed tokens')
        return self.global_probe.for_views(image[None],level,[View(level,0,0,0)])[0].reshape(-1,self.global_probe.model.hidden_size)
    @property
    def forward_calls(self): return self.local.forward_calls+self.global_probe.forward_calls

@torch.no_grad()
def fused_canvas_features(x,views,probe,cfg,level,*,cached_features=None):
    b=cfg.base_cfg; cell=b.latent_cell
    # Multiple proposal banks can reuse the same canvas windows. Probe each
    # coordinate once, then restore multiplicity for identical fusion weights.
    unique=[];lookup={};indices=[]
    for view in views:
        key=(view.r,view.c)
        if key not in lookup:
            lookup[key]=len(unique);unique.append(view)
        indices.append(lookup[key])
    if cached_features is not None:
        features=torch.stack([cached_features[(v.r,v.c)] for v in views]).float()
    elif len(unique)==len(views):
        features=probe.for_views(crop_views(x,views,b.R),level,views).float()
    else:
        values=probe.for_views(crop_views(x,unique,b.R),level,unique).float()
        features=values[torch.tensor(indices,device=values.device)]
    weight=window_logw(b.R,b.fusion.win_eps,b.fusion.win_strength,x.device).exp()
    cell_weight=F.avg_pool2d(weight[None,None],cell)[0,0]
    result=torch.zeros((x.shape[-2]//cell,x.shape[-1]//cell,features.shape[-1]),device=x.device,dtype=torch.float32)
    for view,feat in zip(views,features):
        r,c=view.r//cell,view.c//cell
        result[r:r+b.features.grid,c:c+b.features.grid] += cell_weight[...,None]*feat
    return F.normalize(result,dim=-1,eps=cfg.numerics.norm_eps).detach()
