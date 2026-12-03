"""Local CLEAR attention for FLUX.2 4B's native [image, reference] token path.

The original 4B sampler appends reference tokens to generated-image tokens and
uses the ordinary model forward. This mask keeps text global and generated
image tokens local; a small reference is global, while a stage-aligned full
reference uses the same local spatial radius in both directions.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.nn.attention.flex_attention import BlockMask,flex_attention


def _bounds(starts,block_size,offset,length,width,order,wrap_length=None):
    index=starts[:,None]+torch.arange(block_size,device=starts.device)[None,:]
    valid=(index>=offset)&(index<offset+length)
    position=(index-offset).clamp(0,length-1)
    if wrap_length is not None:position=position.remainder(wrap_length)
    if order is not None:position=order[position]
    row,col=position//width,position%width
    height=((wrap_length or length)+width-1)//width
    return (torch.where(valid,row,height).amin(-1),
            torch.where(valid,row,-1).amax(-1),
            torch.where(valid,col,width).amin(-1),
            torch.where(valid,col,-1).amax(-1))


def _near_boxes(a,b,radius,radius_xy=None):
    ar0,ar1,ac0,ac1=a;br0,br1,bc0,bc1=b
    dr=torch.maximum(ar0[:,None]-br1[None,:],br0[None,:]-ar1[:,None]).clamp_min(0)
    dc=torch.maximum(ac0[:,None]-bc1[None,:],bc0[None,:]-ac1[:,None]).clamp_min(0)
    if radius_xy is None:return dr.square()+dc.square()<radius*radius
    rx,ry=radius_xy
    return (dr.float()/ry).square()+(dc.float()/rx).square()<1


def concat_reference_mask(height,width,text_tokens,ref_tokens,ref_width,radii,
                          block_size,device,order=None,aligned_local=False,radius_xy=None):
    image_tokens=height*width
    if aligned_local and (ref_tokens%image_tokens!=0 or ref_width!=width):
        raise ValueError('Each aligned reference must match the generated token grid')
    ref_start=text_tokens+image_tokens
    length=ref_start+ref_tokens
    radius=torch.tensor(radii,device=device,dtype=torch.int32)

    def mask_mod(b,h,q,k):
        q_img=(q>=text_tokens)&(q<ref_start)
        k_img=(k>=text_tokens)&(k<ref_start)
        q_ref=q>=ref_start;k_ref=k>=ref_start
        qi=(q-text_tokens).clamp(0,image_tokens-1)
        ki=(k-text_tokens).clamp(0,image_tokens-1)
        qr=(q-ref_start).clamp(0,ref_tokens-1)
        kr=(k-ref_start).clamp(0,ref_tokens-1)
        if aligned_local:
            qr=qr.remainder(image_tokens);kr=kr.remainder(image_tokens)
        if order is not None:
            qi=order[qi];ki=order[ki]
            if aligned_local:qr=order[qr];kr=order[kr]
        def near(a,b):
            dr=a//width-b//width;dc=a%width-b%width
            if radius_xy is None:return dr.square()+dc.square()<radius[b_idx].square()
            rx,ry=radius_xy
            return (dr.float()/ry).square()+(dc.float()/rx).square()<1
        b_idx=b
        img_img=near(qi,ki)
        if aligned_local:
            img_ref=near(qi,kr);ref_img=near(qr,ki);ref_ref=near(qr,kr)
        else:img_ref=ref_img=ref_ref=torch.ones_like(img_img)
        permitted=(q<text_tokens)|(k<text_tokens)|(
            (q_img&k_img&img_img)|(q_img&k_ref&img_ref)|
            (q_ref&k_img&ref_img)|(q_ref&k_ref&ref_ref))
        return (q<length)&(k<length)&permitted

    starts=torch.arange(0,length,block_size,device=device)
    ends=(starts+block_size).clamp_max(length)
    text=starts<text_tokens
    img=(ends>text_tokens)&(starts<ref_start)
    ref=ends>ref_start
    ib=_bounds(starts,block_size,text_tokens,image_tokens,width,order)
    rb=_bounds(starts,block_size,ref_start,ref_tokens,ref_width,
               order if aligned_local else None,
               wrap_length=image_tokens if aligned_local else None)
    possible=[]
    for r in radii:
        ii=_near_boxes(ib,ib,r,radius_xy)
        if aligned_local:
            ir=_near_boxes(ib,rb,r,radius_xy)
            ri=_near_boxes(rb,ib,r,radius_xy)
            rr=_near_boxes(rb,rb,r,radius_xy)
        else:ir=ri=rr=torch.ones_like(ii)
        support=text[:,None]|text[None,:]|(
            (img[:,None]&img[None,:]&ii)|
            (img[:,None]&ref[None,:]&ir)|
            (ref[:,None]&img[None,:]&ri)|
            (ref[:,None]&ref[None,:]&rr))
        possible.append(support)
    possible=torch.stack(possible)
    counts=possible.sum(-1,dtype=torch.int32)[:,None].contiguous()
    indices=torch.argsort(possible.to(torch.int32),dim=-1,descending=True,stable=True)[:,None].to(torch.int32).contiguous()
    return BlockMask.from_kv_blocks(counts,indices,torch.zeros_like(counts),
        torch.zeros_like(indices),BLOCK_SIZE=block_size,mask_mod=mask_mod,
        seq_lengths=(length,length))


class NativeConcatAttention:
    def __init__(self,cfg):
        self.cfg=cfg;self.cache=OrderedDict();self.compiled=None;self.calls=0

    def __call__(self,q,k,v,*,height,width,text_tokens,ref_height,ref_width,radii,
                 order=None,reference_local=False):
        ref_tokens=ref_height*ref_width
        length=text_tokens+height*width+ref_tokens
        if q.shape!=k.shape or q.shape!=v.shape or q.shape[-2]!=length:
            raise ValueError(f'Expected [text,image,reference] QKV length {length}; '
                             f'got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)} '
                             f'for text={text_tokens}, image={height}x{width}, '
                             f'reference={ref_height}x{ref_width}')
        self.calls+=1
        if self.cfg.backend=='dense':
            if length>self.cfg.max_dense_tokens:
                raise ValueError('Dense native-reference attention exceeds max_dense_tokens')
            mask=concat_reference_mask(height,width,text_tokens,ref_tokens,ref_width,
                radii,self.cfg.block_size,q.device,order,reference_local,self.cfg.radius_xy).mask_mod
            qi=torch.arange(length,device=q.device)[None,:,None]
            ki=torch.arange(length,device=q.device)[None,None,:]
            bi=torch.arange(len(radii),device=q.device)[:,None,None]
            allowed=mask(bi,0,qi,ki)[:,None]
            return F.scaled_dot_product_attention(q,k,v,attn_mask=allowed)
        if q.device.type!='cuda':raise ValueError('Flex native-reference attention requires CUDA')
        key=(height,width,text_tokens,ref_tokens,ref_width,tuple(radii),str(q.device),
             reference_local,self.cfg.block_size,self.cfg.token_order,tuple(self.cfg.tile_size),
             None if self.cfg.radius_xy is None else tuple(self.cfg.radius_xy))
        if key not in self.cache:
            self.cache[key]=concat_reference_mask(height,width,text_tokens,ref_tokens,ref_width,
                radii,self.cfg.block_size,q.device,order,reference_local,self.cfg.radius_xy)
            if len(self.cache)>self.cfg.mask_cache_size:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        if self.compiled is None:self.compiled=torch.compile(flex_attention,dynamic=False)
        return self.compiled(q,k,v,block_mask=self.cache[key])

    def scope(self,**layout):return NativeConcatAttentionMode(self,layout)


class NativeConcatAttentionMode(TorchFunctionMode):
    def __init__(self,attention,layout):self.attention=attention;self.layout=layout

    def __torch_function__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func is F.scaled_dot_product_attention:
            q,k,v=args[:3]
            if q.shape[-2]==0:return torch.empty_like(q)
            if kwargs.get('attn_mask') is not None or kwargs.get('is_causal',False):
                raise ValueError('Native reference local attention needs unmasked noncausal SDPA')
            return self.attention(q,k,v,**self.layout)
        return func(*args,**kwargs)
