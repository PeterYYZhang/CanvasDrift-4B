"""Reference-only global feature drift with identical positive/negative support."""
import math
import torch
import torch.nn.functional as F
from canvasdrift_common.kernels import compute_V
from .scale_ops import gaussian
from .features import global_attention

def needs_global_features(cfg):
    """Zero gradient budget is a no-op only when disagreement modulation is off."""
    return cfg.global_.enabled and (cfg.global_.budget_ratio > 0 or cfg.global_.mu.enabled)


@torch.no_grad()
def field(query,positive,negative,cfg):
    """Explicit sets permit antisymmetry testing with a fixed query."""
    n=query.shape[0];side=math.isqrt(n)
    if side*side!=n or positive.shape!=query.shape or negative.shape!=query.shape:
        raise ValueError('Global feature sets must share a square cell grid')
    coords=torch.stack(torch.meshgrid(torch.arange(side,device=query.device,dtype=torch.float32)+.5,
                                     torch.arange(side,device=query.device,dtype=torch.float32)+.5,indexing='ij'),-1).reshape(-1,2)
    result=compute_V(query.float(),positive.float(),negative.float(),positive.float(),negative.float(),
                     cfg.temps,[cfg.rho],coords,coords,coords,exclude_self_neg=False,
                     cdist_chunk=cfg.chunk_rows or n,spatial_radius=cfg.radius,x_val=query.float())
    return result/len(cfg.temps) if cfg.temp_reduce=='mean' else result

@torch.no_grad()
def make_mu(v,cfg,levels):
    g=cfg.global_;n=v.norm(dim=-1);grid=math.isqrt(len(n))
    if g.enabled and g.mu.enabled:
        divisor=torch.quantile(n,g.mu.quantile).clamp_min(g.mu.abs_floor)
        small=(n/divisor).clamp(0,1).reshape(1,grid,grid)
        small=gaussian(small,g.mu.smooth_sigma_cells,cfg.scale_ops.truncate).clamp(0,1)
    else:small=torch.zeros((1,grid,grid),device=v.device,dtype=torch.float32)
    maps={l:F.interpolate(small[None],size=(side,side),mode='bilinear',align_corners=False)[0,0].detach() for l,side in levels.items()}
    stats={'v_norm_mean':float(n.mean()),'v_norm_q90':float(torch.quantile(n,.9)),'v_norm_max':float(n.max()),
           'mu_mean':float(small.mean()),'mu_max':float(small.max()),'mu_area_above_half':float((small>.5).float().mean())}
    return maps,stats

@torch.no_grad()
def reference_features(reference,features,cfg):
    with global_attention(reference,cfg):
        y=features.global_features(reference.detach()).float().detach()
    scale=y.norm(dim=-1).mean().clamp_min(cfg.numerics.norm_eps)
    return (y/scale).detach(),scale.detach()


def global_gradient(canvas,reference,features,ops,cfg):
    with global_attention(canvas,cfg):
        positive,scale=reference
        leaf=canvas.detach().requires_grad_(True)
        view=leaf if cfg.global_.input_resolution=='full' else ops.down_state(leaf,cfg.base_cfg.L)
        query=features.global_features(view).float()/scale
        v=field(query.detach(),positive,query.detach(),cfg.global_)
        target=(query.detach()+v).detach()
        loss=(query-target).square().mean()
        grad=torch.autograd.grad(loss,leaf)[0].detach().float()
        if not torch.isfinite(grad).all():raise RuntimeError('Non-finite global gradient')
        maps,stats=make_mu(v,cfg,{l:cfg.base_cfg.side//cfg.scale_factor(l) for l in range(cfg.base_cfg.L+1)})
        stats['loss']=float(loss.detach());stats['gradient_norm']=float(grad.norm())
        return grad,maps,stats


class GlobalBudget:
    def __init__(self,baseline,cfg):
        self.baseline=float(baseline);self.cfg=cfg
        self.limit=cfg.global_.budget_ratio*self.baseline
        self.base=None
    def apply(self,grad):
        norm=float(grad.norm());coefficient=0.
        if self.limit>0 and norm>self.cfg.numerics.grad_floor:
            value=self.limit/(norm+self.cfg.numerics.eps)
            if self.base is None:self.base=value
            coefficient=min(self.base,value)
        return -coefficient*grad,{'b_h':self.baseline,'global_budget':self.limit,
                                  'lambda_G_base':self.base,'lambda_G':coefficient,
                                  'global_step_norm':coefficient*norm}
