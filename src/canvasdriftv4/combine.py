"""Recursive displacement agreement across scales; not a P optimization step."""
import torch
import torch.nn.functional as F

@torch.no_grad()
def combine_scales(displacements,alpha,mu,ops,kappa,*,support=None):
    factor=1-kappa*mu
    delta=factor*displacements[0]
    fine=alpha[0]*factor
    if support is not None:
        delta=delta*support[0][None]
        fine=fine*support[0]
    cumulative=0.
    gammas={}
    for level in range(1,len(displacements)):
        if alpha[level]==0:
            gammas[level]={'min':0.,'max':0.}
            continue
        weight=alpha[level]
        if support is not None:
            weight=weight*F.interpolate(support[level].float()[None,None],size=mu.shape,mode='nearest')[0,0]
        cumulative=cumulative+weight
        denominator=fine+cumulative
        gamma=(weight/denominator if support is None else
               torch.where(denominator>0,weight/denominator.clamp_min(torch.finfo(delta.dtype).tiny),0.))
        residual=displacements[level]-ops.down_delta(delta,level)
        if support is not None:residual=residual*support[level][None]
        delta=delta+gamma*ops.up_delta(residual,level)
        gammas[level]={'min':float(gamma.min()),'max':float(gamma.max())}
    return delta,gammas
