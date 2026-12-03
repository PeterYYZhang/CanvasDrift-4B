"""Arbitrary increasing grid sizes: physical signal resize and isometric noise lift.

The polar factor of area pooling has orthonormal rows. Its transpose injects
low-resolution noise coefficients, and the orthogonal complement of independent
Gaussian noise supplies missing coefficients. Integer ratios use the legacy path.
"""
from functools import lru_cache
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from canvasdrift_common.config import Config as BaseConfig
from canvasdrift_common.latent_ops import resize_clean_latent,lift_noise
from .scale_ops import ScaleOperators,physical_down,physical_up

@lru_cache(maxsize=16)
def _area_isometry(low,high):
    if not 0<low<=high:raise ValueError('noise projection requires 0 < low <= high')
    starts=torch.arange(low,dtype=torch.float64)[:,None]*(high/low)
    pixels=torch.arange(high,dtype=torch.float64)[None,:]
    area=(torch.minimum(starts+high/low,pixels+1)-torch.maximum(starts,pixels)).clamp_min(0)/(high/low)
    vals,vecs=torch.linalg.eigh(area@area.T)
    if vals.min()<=0:raise ValueError('rank-deficient area projection')
    return ((vecs*vals.rsqrt()[None,:])@vecs.T@area).float()

def projection(low,high,like):
    return _area_isometry(low,high).to(device=like.device,dtype=torch.float32)

def apply_matrix(x,matrix):
    return torch.matmul(torch.matmul(matrix,x.float()),matrix.T)

@torch.no_grad()
def resize_noise_coefficients(noise,size,space='packed'):
    old=noise.shape[-1]
    if size==old:return noise
    if size>old:raise ValueError('coefficient extraction must downsample')
    x=F.pixel_shuffle(noise[None],2)[0] if space=='physical' else noise
    target=size*2 if space=='physical' else size
    if old%size==0:
        a=old//size;low=a*F.avg_pool2d(x[None],a)[0]
    else:low=apply_matrix(x,projection(target,x.shape[-1],x))
    return F.pixel_unshuffle(low[None],2)[0] if space=='physical' else low

@torch.no_grad()
def resize_noise(noise,eta,space):
    old,new=noise.shape[-1],eta.shape[-1]
    if new<old:raise ValueError('noise lifting cannot shrink the grid')
    if new%old==0:return lift_noise(noise,eta,new//old,space=space)
    if eta.shape[:-2]!=noise.shape[:-2]:raise ValueError('noise channels must match')
    low=F.pixel_shuffle(noise[None],2)[0] if space=='physical' else noise
    high=F.pixel_shuffle(eta[None],2)[0] if space=='physical' else eta
    d=projection(low.shape[-1],high.shape[-1],low)
    result=apply_matrix(low,d.T)+high-apply_matrix(apply_matrix(high,d),d.T)
    return F.pixel_unshuffle(result[None],2)[0] if space=='physical' else result

@torch.no_grad()
def resize_signal(clean,size,ae,mode):
    if size%clean.shape[-1]==0:return resize_clean_latent(clean,size//clean.shape[-1],ae,mode=mode)
    if mode=='packed_nearest':return F.interpolate(clean[None],size=(size,size),mode='nearest')[0]
    if mode=='packed_bilinear':return F.interpolate(clean[None],size=(size,size),mode='bilinear',align_corners=False)[0]
    physical=F.pixel_shuffle(ae.inv_normalize(clean[None].float()),2)
    physical=F.interpolate(physical,size=(size*2,size*2),mode='bilinear',align_corners=False)
    return ae.normalize(F.pixel_unshuffle(physical,2))[0]

@dataclass
class ThreeKBaseConfig(BaseConfig):
    """Internal validated 3x stage: scales are 3x, 1.5x and native."""
    @property
    def L(self):return 2

class StageScaleOperators(ScaleOperators):
    def __init__(self,ae,cfg,factors):
        super().__init__(ae,cfg);self.factors=factors
    def down_state(self,x,level):
        a=self.factors[level]
        if a==1:return x
        physical=self.unpack(self.ae.inv_normalize(x[None].float()))
        return self.ae.normalize(self.pack(physical_down(physical,a,self.sigma_factor,self.cfg.truncate)))[0]
    def down_delta(self,x,level):
        a=self.factors[level]
        if a==1:return x
        scale=self.std(x)
        return self.pack(physical_down(self.unpack(x*scale),a,self.sigma_factor,self.cfg.truncate))/scale
    def up_delta(self,x,level):
        a=self.factors[level]
        if a==1:return x
        scale=self.std(x)
        return self.pack(physical_up(self.unpack(x*scale),a,self.sigma_factor,self.cfg.truncate))/scale
