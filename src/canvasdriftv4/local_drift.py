"""Patch-exact local latent drift with streamed query rows and sparse windows.

Windows are sparse slots, so two unrelated windows can never form a patch
across a slot boundary. Query patches and candidate patches retain independent
replicate boundaries. No local feature or latent backward pass is performed.
"""
from dataclasses import dataclass
import itertools
import math
import torch
import torch.nn.functional as F
from canvasdrift_common.kernels import _row_softmax
from canvasdrift_common.windows import window_logw


def patches(x,p):
    return F.unfold(F.pad(x[None],(p//2,)*4,mode='replicate'),p)[0]

def write_patches(v,height,width,p):
    result=F.fold(v[None],(height,width),p,padding=p//2)[0]
    count=F.fold(torch.ones((1,p*p,height*width),device=v.device,dtype=v.dtype),(height,width),p,padding=p//2)[0]
    return result/count

class PatchValues:
    """Lazy patch gather: chunked runs never unfold a whole token canvas."""
    def __init__(self,image,p):
        self.image=image;self.p=p;self.device=image.device
        self.shape=(image.shape[0]*p*p,image.shape[1]*image.shape[2])
    def __getitem__(self,index):
        _,centers=index;h,w=self.image.shape[-2:]
        r,c=centers//w,centers%w
        values=[self.image[:,(r+dr).clamp(0,h-1),(c+dc).clamp(0,w-1)]
                for dr in range(-(self.p//2),self.p//2+1)
                for dc in range(-(self.p//2),self.p//2+1)]
        return torch.stack(values,1).reshape(self.shape[0],-1)

@dataclass
class Slot:
    image: torch.Tensor
    feature: torch.Tensor
    row: int
    col: int
    prior: torch.Tensor
    valid: torch.Tensor
    patch_values: torch.Tensor | PatchValues

@dataclass
class Bank:
    slots: list
    prior_sum: torch.Tensor
    patch: int
    cell: int
    structure_stats: dict | None = None

@torch.no_grad()
def build_slots(views,candidates,features,side,cfg,*,anchor=None):
    b=cfg.base_cfg; p=cfg.local.patch; radius=p//2
    items=[(v.r,v.c,c,f,1.) for v,c,f in zip(views,candidates,features)]
    if anchor is not None:
        image,feature,beta=anchor; items.append((0,0,image,feature,beta))
    slots=[]; total=torch.zeros((side,side),device=candidates.device,dtype=torch.float32)
    for row,col,image,feature,bias in items:
        size=image.shape[-1]
        prior=(window_logw(size,b.fusion.win_eps,b.fusion.win_strength,image.device).exp()
               if cfg.local.window_prior=='hann' else torch.ones((size,size),device=image.device,dtype=torch.float32)) * bias
        valid=torch.ones_like(prior,dtype=torch.bool)
        if radius:
            if row>0:valid[:radius]=False
            if col>0:valid[:,:radius]=False
            if row+size<side:valid[-radius:]=False
            if col+size<side:valid[:,-radius:]=False
        total[row:row+size,col:col+size] += prior*valid
        slots.append(Slot(image.detach().float(),feature.detach().float(),row,col,prior,valid,PatchValues(image.float(),p) if cfg.local.chunk_rows else patches(image.float(),p)))
    return Bank(slots,total,p,b.latent_cell)


def _positive_entries(xpatch,phi,bank,rows,width,offsets):
    start,stop=rows; device=xpatch.device; cell=bank.cell
    for s,slot in enumerate(bank.slots):
        size=slot.image.shape[-1]
        for j,(dr,dc) in enumerate(offsets):
            top=max(start,slot.row-dr); bottom=min(stop,slot.row+size-dr)
            left=max(0,slot.col-dc); right=min(width,slot.col+size-dc)
            if top>=bottom or left>=right:continue
            rr,cc=torch.meshgrid(torch.arange(top,bottom,device=device),torch.arange(left,right,device=device),indexing='ij')
            rr,cc=rr.flatten(),cc.flatten(); vr,vc=rr+dr-slot.row,cc+dc-slot.col
            valid=slot.valid[vr,vc]
            rr,cc,vr,vc=rr[valid],cc[valid],vr[valid],vc[valid]
            if rr.numel()==0:continue
            q=rr*width+cc; ids=(rr-start)*width+cc; ci=vr*size+vc
            lat=(xpatch[:,q]-slot.patch_values[:,ci]).square().mean(0)
            feat=(phi[rr//cell,cc//cell]-slot.feature[vr//cell,vc//cell]).square().sum(-1)
            yield s*len(offsets)+j,ids,q,ci,lat,feat,slot.prior[vr,vc],dr*dr+dc*dc,slot


def _negative_entries(xpatch,phi,bank,rows,width,height,offsets):
    start,stop=rows; device=xpatch.device; cell=bank.cell
    rr,cc=torch.meshgrid(torch.arange(start,stop,device=device),torch.arange(width,device=device),indexing='ij')
    rr,cc=rr.flatten(),cc.flatten()
    for j,(dr,dc) in enumerate(offsets):
        vr,vc=rr+dr,cc+dc
        valid=(vr>=0)&(vr<height)&(vc>=0)&(vc<width)
        r,c,vr,vc=rr[valid],cc[valid],vr[valid],vc[valid]
        q=r*width+c; ci=vr*width+vc; ids=(r-start)*width+c
        lat=(xpatch[:,q]-xpatch[:,ci]).square().mean(0)
        feat=(phi[r//cell,c//cell]-phi[vr//cell,vc//cell]).square().sum(-1)
        prior=bank.prior_sum[vr,vc]
        yield j,ids,q,ci,lat,feat,prior,dr*dr+dc*dc


@torch.no_grad()
def local_latent_drift(x,bank,phi,cfg,*,normalizers=None):
    lc=cfg.local; h,w=x.shape[-2:]; p=lc.patch
    if not lc.enabled:return torch.zeros_like(x),{'disabled':True}
    xp=PatchValues(x.float(),p) if lc.chunk_rows else patches(x.float(),p)
    offsets=list(itertools.product(range(-lc.offset_radius,lc.offset_radius+1),repeat=2))
    chunk=lc.chunk_rows or h; row_ranges=[(i,min(i+chunk,h)) for i in range(0,h,chunk)]
    if normalizers is None:
        sums=torch.zeros(3,device=x.device,dtype=torch.float32)
        for rows in row_ranges:
            for _,_,_,_,lat,feat,_,_,_ in _positive_entries(xp,phi,bank,rows,w,offsets):
                sums += torch.stack((lat.sum(),feat.sum(),lat.new_tensor(lat.numel())))
        means=sums[:2]/sums[2].clamp_min(1)+cfg.numerics.eps
    else:means=x.new_tensor(normalizers)
    output=torch.zeros_like(x,dtype=torch.float32)
    count=F.fold(torch.ones((1,p*p,h*w),device=x.device,dtype=torch.float32),(h,w),p,padding=p//2)[0]
    entropies=torch.zeros(len(lc.temps),device=x.device,dtype=torch.float32); self_weights=entropies.clone(); empty=0
    middle=offsets.index((0,0)); M=len(bank.slots)*len(offsets)
    for rows in row_ranges:
        start,stop=rows; n=(stop-start)*w
        dp=torch.zeros((M,n),device=x.device,dtype=torch.float32); pp=torch.full_like(dp,-torch.inf)
        dn=torch.zeros((len(offsets),n),device=x.device,dtype=torch.float32); pn=torch.full_like(dn,-torch.inf)
        split=lc.feature_temp is not None
        fp=torch.zeros_like(dp) if split else None
        fn=torch.zeros_like(dn) if split else None
        for j,ids,_,_,lat,feat,prior,dist,_ in _positive_entries(xp,phi,bank,rows,w,offsets):
            if split:
                dp[j,ids]=lat/means[0];fp[j,ids]=lc.feature_weight*feat/means[1]
            else:
                dp[j,ids]=lat/means[0]+lc.feature_weight*feat/means[1]
            pp[j,ids]=prior.log()-dist/(2*lc.rho**2)
        for j,ids,_,_,lat,feat,prior,dist in _negative_entries(xp,phi,bank,rows,w,h,offsets):
            if split:
                dn[j,ids]=lat/means[0];fn[j,ids]=lc.feature_weight*feat/means[1]
            else:
                dn[j,ids]=lat/means[0]+lc.feature_weight*feat/means[1]
            pn[j,ids]=prior.log()-dist/(2*lc.rho**2)
        has_positive=torch.isfinite(pp).any(0); empty+=int((~has_positive).sum())
        ap=torch.zeros_like(dp); an=torch.zeros_like(dn)
        for k,temp in enumerate(lc.temps):
            lp=pp if math.isinf(temp) else pp-dp/(2*temp**2)
            ln=pn if math.isinf(temp) else pn-dn/(2*temp**2)
            if split:
                lp=lp-fp/(2*lc.feature_temp**2)
                ln=ln-fn/(2*lc.feature_temp**2)
            wp=_row_softmax(lp.T).T; wn=_row_softmax(ln.T).T
            ap+=wp; an+=wn
            entropies[k]+=(-(wp*wp.clamp_min(cfg.numerics.eps).log()).sum(0)).sum()
            self_weights[k]+=wn[middle].sum()
        if lc.temp_reduce=='mean':ap/=len(lc.temps); an/=len(lc.temps)
        if not lc.repulsion:an.zero_()
        field=torch.zeros((xp.shape[0],n),device=x.device,dtype=torch.float32)
        for j,ids,q,ci,_,_,_,_,slot in _positive_entries(xp,phi,bank,rows,w,offsets):
            field[:,ids] += ap[j,ids]*(slot.patch_values[:,ci]-xp[:,q])
        for j,ids,q,ci,_,_,_,_ in _negative_entries(xp,phi,bank,rows,w,h,offsets):
            field[:,ids] -= an[j,ids]*(xp[:,ci]-xp[:,q])
        if bank.structure_stats is not None:
            # A neighbouring accepted patch cannot rescue an entirely rejected location.
            has_positive = has_positive & (bank.prior_sum[start:stop].reshape(-1)>0)
        field *= has_positive[None]
        # Fold a row chunk with a halo, then crop away slots outside the canvas.
        folded=F.fold(field[None],(stop-start+p-1,w+p-1),p)[0]
        dst0=max(0,start-p//2); dst1=min(h,stop+p//2)
        src0=dst0-(start-p//2); src1=src0+dst1-dst0
        output[:,dst0:dst1] += folded[:,src0:src1,p//2:p//2+w]
    output/=count
    if bank.structure_stats is not None:
        # Patch folding otherwise leaks neighbouring displacements into rejected tokens.
        output *= (bank.prior_sum>0)[None]
    stats={'m_lat':float(means[0]),'m_feat':float(means[1]),'empty_positive_fraction':empty/(h*w),
           'temperatures':[{'temp':temp,'feature_temp':lc.feature_temp if lc.feature_temp is not None else temp,'positive_entropy':float(entropies[i]/(h*w)),
                            'negative_self_weight':float(self_weights[i]/(h*w))} for i,temp in enumerate(lc.temps)]}
    if bank.structure_stats is not None:stats['structure_gate']=bank.structure_stats
    return output,stats
