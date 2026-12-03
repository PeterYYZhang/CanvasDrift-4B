"""Batched-offset implementation of the existing sparse patch drift.

Distances are evaluated once per iteration, retained as scalar maps, and reused
for normalization and logits. Patch vectors are gathered again only for writeback.
Windows remain sparse; all offsets within each window are processed together.
"""
import itertools,math
import torch
import torch.nn.functional as F
from canvasdrift_common.kernels import _row_softmax
from canvasdriftv4.local_drift import PatchValues


def _hard_weights(distance, log_prior):
    """One deterministic winner per query column, with zero for empty columns.

    Minimize distance first. Exact ties prefer the larger prior (including the
    spatial term), then the first slot/offset in stable enumeration order. This
    is explicit hard assignment, not the prior-weighted mixture of tied minima
    in the mathematical softmax limit. No temperature division or randomness.
    """
    weights = torch.zeros_like(distance)
    if distance.shape[0] == 0:
        return weights
    valid = torch.isfinite(log_prior) & torch.isfinite(distance)
    minimum = distance.masked_fill(~valid, torch.inf).amin(0, keepdim=True)
    tied = valid & (distance == minimum)
    winner = log_prior.masked_fill(~tied, -torch.inf).argmax(0, keepdim=True)
    return weights.scatter_(0, winner, valid.any(0, keepdim=True).to(weights.dtype))


def groups(x,bank,rows,offsets):
    h,w=x.shape[-2:];start,stop=rows;radius=(math.isqrt(len(offsets))-1)//2
    for index,slot in enumerate(bank.slots):
        side=slot.image.shape[-1]
        top=max(start,slot.row-radius);bottom=min(stop,slot.row+side+radius)
        left=max(0,slot.col-radius);right=min(w,slot.col+side+radius)
        if top>=bottom or left>=right:continue
        rr,cc=torch.meshgrid(torch.arange(top,bottom,device=x.device),torch.arange(left,right,device=x.device),indexing='ij')
        rr,cc=rr.flatten(),cc.flatten()
        vr=rr[None]+offsets[:,0,None]-slot.row;vc=cc[None]+offsets[:,1,None]-slot.col
        valid=(vr>=0)&(vr<side)&(vc>=0)&(vc<side)
        vr=vr.clamp(0,side-1);vc=vc.clamp(0,side-1)
        valid=valid&slot.valid[vr,vc]
        yield index,slot,(rr-start)*w+cc,rr*w+cc,vr*side+vc,valid,rr,cc,vr,vc


def negatives(x,rows,offsets):
    h,w=x.shape[-2:];start,stop=rows
    rr,cc=torch.meshgrid(torch.arange(start,stop,device=x.device),torch.arange(w,device=x.device),indexing='ij')
    rr,cc=rr.flatten(),cc.flatten()
    vr=rr[None]+offsets[:,0,None];vc=cc[None]+offsets[:,1,None]
    valid=(vr>=0)&(vr<h)&(vc>=0)&(vc<w)
    vr=vr.clamp(0,h-1);vc=vc.clamp(0,w-1)
    return rr*w+cc,vr*w+vc,valid,rr,cc,vr,vc


def distances(qpatch,cpatch,qfeat,cfeat):
    # Reductions are over patch elements / feature channels, as in V4.
    return (qpatch[:,None]-cpatch).square().mean(0),(qfeat[None]-cfeat).square().sum(-1)


@torch.no_grad()
def local_latent_drift(x,bank,phi,cfg,*,normalizers=None,branch_labels=None,branch_masses=None):
    lc=cfg.local;h,w=x.shape[-2:];p=lc.patch;device=x.device
    if not lc.enabled:return torch.zeros_like(x),{'disabled':True}
    offsets=torch.tensor(list(itertools.product(range(-lc.offset_radius,lc.offset_radius+1),repeat=2)),device=device)
    count_offsets=len(offsets);middle=count_offsets//2;M=len(bank.slots)*count_offsets
    if branch_labels is not None and len(branch_labels)!=len(bank.slots):
        raise ValueError('One branch label is required per candidate slot')
    branch_rows={name:torch.tensor([i*count_offsets+j for i,label in enumerate(branch_labels) if label==name
                                   for j in range(count_offsets)],device=device)
                 for name in dict.fromkeys(branch_labels or [])}
    branch_weights={name:torch.zeros(len(lc.temps),device=device) for name in branch_rows}
    branch_winners={name:torch.zeros(len(lc.temps),device=device) for name in branch_rows}
    branch_priors={}
    if branch_masses is not None:
        if (set(branch_masses)!=set(branch_rows) or
                any(not math.isfinite(v) or v<0 for v in branch_masses.values()) or
                sum(branch_masses.values())<=0):
            raise ValueError('Branch masses require all labels and finite nonnegative values with positive sum')
        # Each positive family has its OWN matched negative coverage prior.
        # Using the pooled prior here would break cancellation under rejection.
        for name in branch_rows:
            prior=torch.zeros((h,w),device=device)
            for slot,label in zip(bank.slots,branch_labels):
                if label==name:
                    side=slot.image.shape[-1]
                    prior[slot.row:slot.row+side,slot.col:slot.col+side]+=slot.prior*slot.valid
            branch_priors[name]=prior
    # A finite work chunk bounds gathered patch/feature memory even when the
    # public chunk_rows is 0. It changes execution only, never the objective.
    chunk=lc.chunk_rows or cfg.clear.drift_chunk_rows
    ranges=[(i,min(i+chunk,h)) for i in range(0,h,chunk)]
    xp=PatchValues(x.float(),p)
    spatial=offsets.square().sum(-1).float()[:,None]/(2*lc.rho**2)
    sums=torch.zeros(3,device=device);cached=[]
    for rows in ranges:
        n=(rows[1]-rows[0])*w
        lat=torch.zeros((M,n),device=device);feat=torch.zeros_like(lat);prior=torch.full_like(lat,-torch.inf)
        for index,slot,ids,q,ci,valid,rr,cc,vr,vc in groups(x,bank,rows,offsets):
            cp=slot.patch_values[:,ci.flatten()].reshape(xp.shape[0],count_offsets,-1)
            dl,df=distances(xp[:,q],cp,phi[rr//bank.cell,cc//bank.cell],slot.feature[vr//bank.cell,vc//bank.cell])
            group=slice(index*count_offsets,(index+1)*count_offsets)
            lat[group,ids]=dl;feat[group,ids]=df
            prior[group,ids]=torch.where(valid,slot.prior[vr,vc].log()-spatial,-torch.inf)
            if normalizers is None:
                sums+=torch.stack((dl.masked_fill(~valid,0).sum(),df.masked_fill(~valid,0).sum(),valid.sum()))
        cached.append((rows,lat,feat,prior))
    means=(sums[:2]/sums[2].clamp_min(1)+cfg.numerics.eps if normalizers is None else x.new_tensor(normalizers))
    output=torch.zeros_like(x,dtype=torch.float32)
    coverage=F.avg_pool2d(torch.ones((1,1,h,w),device=device),p,stride=1,padding=p//2,divisor_override=1)[0]
    entropies=torch.zeros(len(lc.temps),device=device);self_weights=entropies.clone();empty=0
    for rows,dl,df,pp in cached:
        start,stop=rows;n=(stop-start)*w
        q,ci,valid,rr,cc,vr,vc=negatives(x,rows,offsets)
        ndl,ndf=distances(xp[:,q],xp[:,ci.flatten()].reshape(xp.shape[0],count_offsets,-1),phi[rr//bank.cell,cc//bank.cell],phi[vr//bank.cell,vc//bank.cell])
        pn=torch.where(valid,bank.prior_sum[vr,vc].log()-spatial,-torch.inf)
        dp=dl/means[0];dn=ndl/means[0]
        fp=lc.feature_weight*df/means[1];fn=lc.feature_weight*ndf/means[1]
        if lc.feature_temp is None:dp=dp+fp;dn=dn+fn
        ap=torch.zeros_like(dp);an=torch.zeros_like(dn)
        has_positive=torch.isfinite(pp).any(0);empty+=int((~has_positive).sum())
        for k,temp in enumerate(lc.temps):
            hard=temp==0
            lp=pp if hard or math.isinf(temp) else pp-dp/(2*temp**2)
            ln=pn if hard or math.isinf(temp) else pn-dn/(2*temp**2)
            if lc.feature_temp is not None:
                lp=lp-fp/(2*lc.feature_temp**2);ln=ln-fn/(2*lc.feature_temp**2)
            if branch_masses is None:
                wp=_hard_weights(dp,lp) if hard else _row_softmax(lp.T).T
                wn=_hard_weights(dn,ln) if hard else _row_softmax(ln.T).T
            else:
                # Cover candidate families instead of letting one family's
                # nearest mode consume the whole positive probability mass.
                masses=torch.stack([torch.isfinite(lp[indices]).any(0)*branch_masses[name]
                                    for name,indices in branch_rows.items()])
                masses=masses/masses.sum(0,keepdim=True).clamp_min(cfg.numerics.eps)
                wp=torch.zeros_like(lp);wn=torch.zeros_like(ln)
                for g,(name,indices) in enumerate(branch_rows.items()):
                    family_prior=torch.where(valid,branch_priors[name][vr,vc].log()-spatial,-torch.inf)
                    family_ln=family_prior if hard or math.isinf(temp) else family_prior-dn/(2*temp**2)
                    if lc.feature_temp is not None:family_ln=family_ln-fn/(2*lc.feature_temp**2)
                    wp[indices]=masses[g]*(_hard_weights(dp[indices],lp[indices]) if hard else _row_softmax(lp[indices].T).T)
                    wn+=masses[g]*(_hard_weights(dn,family_ln) if hard else _row_softmax(family_ln.T).T)
            if branch_rows:
                winner=wp.argmax(0)
                for name,indices in branch_rows.items():
                    branch_weights[name][k]+=wp[indices].sum()
                    branch_winners[name][k]+=torch.isin(winner,indices).logical_and(has_positive).sum()
            ap+=wp;an+=wn
            entropies[k]+=(-(wp*wp.clamp_min(cfg.numerics.eps).log()).sum(0)).sum()
            self_weights[k]+=wn[middle].sum()
        if lc.temp_reduce=='mean':ap/=len(lc.temps);an/=len(lc.temps)
        field=torch.zeros((xp.shape[0],n),device=device)
        for index,slot,ids,q,ci,valid,rr,cc,vr,vc in groups(x,bank,rows,offsets):
            cp=slot.patch_values[:,ci.flatten()].reshape(xp.shape[0],count_offsets,-1)
            weights=ap[index*count_offsets:(index+1)*count_offsets,ids]
            field[:,ids]+=(weights[None]*(cp-xp[:,q][:,None])).sum(1)
        if lc.repulsion:
            q,ci,valid,*_=negatives(x,rows,offsets)
            field-=(an[None]*(xp[:,ci.flatten()].reshape(xp.shape[0],count_offsets,-1)-xp[:,q][:,None])).sum(1)
        if bank.structure_stats is not None:has_positive &= bank.prior_sum[start:stop].reshape(-1)>0
        field*=has_positive[None]
        folded=F.fold(field[None],(stop-start+p-1,w+p-1),p)[0]
        dst0=max(0,start-p//2);dst1=min(h,stop+p//2);src0=dst0-(start-p//2)
        output[:,dst0:dst1]+=folded[:,src0:src0+dst1-dst0,p//2:p//2+w]
    output/=coverage
    if bank.structure_stats is not None:output*=(bank.prior_sum>0)[None]
    stats={'m_lat':float(means[0]),'m_feat':float(means[1]),'empty_positive_fraction':empty/(h*w),
        'temperatures':[{'temp':t,'selection':'hard_nearest' if t==0 else 'softmax',
                         'feature_temp':lc.feature_temp if lc.feature_temp is not None else t,'positive_entropy':float(entropies[i]/(h*w)),'negative_self_weight':float(self_weights[i]/(h*w))} for i,t in enumerate(lc.temps)]}
    if bank.structure_stats is not None:stats['structure_gate']=bank.structure_stats
    if branch_rows:
        stats['branches']={name:[dict(temp=t,weight_mean=float(branch_weights[name][i]/(h*w)),
                                    winner_fraction=float(branch_winners[name][i]/(h*w)))
                                for i,t in enumerate(lc.temps)] for name in branch_rows}
        stats['branch_masses']=branch_masses
    return output,stats
