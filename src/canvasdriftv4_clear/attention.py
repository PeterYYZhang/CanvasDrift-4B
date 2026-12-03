"""CLEAR Eq. 3: circular image neighborhoods, globally visible text tokens.

Scoped interception affects proposal forwards only. Block metadata is built in
O((N/block_size)^2) space; no N x N dense mask is allocated on the Flex path.
"""
from collections import OrderedDict
import time
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.nn.attention.flex_attention import BlockMask,flex_attention


def image_permutation(height,width,tile_size,device):
    """New sequence index -> original row-major index, including ragged edges."""
    th,tw=tile_size
    index=torch.arange(height*width,device=device)
    row,col=index//width,index%width
    key=((row//th)*((width+tw-1)//tw)+col//tw)*(th*tw)+(row%th)*tw+col%tw
    return torch.argsort(key)


def mask_function(height,width,text_tokens,radii,device,image_order=None,global_tokens=0,radius_xy=None):
    radii_tensor=torch.tensor(radii,device=device,dtype=torch.int32)
    total=text_tokens+height*width
    def allowed(b,h,q,k):
        qi=q-text_tokens;ki=k-text_tokens
        if image_order is not None:
            qi=image_order[qi.clamp(0,height*width-1)]
            ki=image_order[ki.clamp(0,height*width-1)]
        dr,dc=qi//width-ki//width,qi%width-ki%width
        if radius_xy is None:
            nearby=dr.square()+dc.square()<radii_tensor[b].square()
        else:
            rx,ry=radius_xy
            nearby=(dr.to(torch.float32)/ry).square()+(dc.to(torch.float32)/rx).square()<1.
        local=(k<total)&((q<text_tokens)|(k<text_tokens)|nearby)
        # Image queries see pooled KV; text queries keep their original support.
        pooled=(q>=text_tokens)&(k>=total)&(k<total+global_tokens)
        return (q<total)&(local|pooled)
    return allowed


def block_support(height,width,text_tokens,radii,block_size,device,image_order=None,radius_xy=None):
    """Conservative rectangle bounds; mask_mod resolves partial blocks exactly."""
    total=text_tokens+height*width
    start=torch.arange(0,total,block_size,device=device)
    end=(start+block_size).clamp_max(total)
    if image_order is None:
        lo=(start-text_tokens).clamp(0,height*width-1)
        hi=(end-text_tokens-1).clamp(0,height*width-1)
        r0,r1=lo//width,hi//width
        c0=torch.where(r0==r1,lo%width,0)
        c1=torch.where(r0==r1,hi%width,width-1)
    else:
        # O(N) coordinate bounds, including mixed text/image and padded blocks.
        index=start[:,None]+torch.arange(block_size,device=device)[None,:]
        valid=(index>=text_tokens)&(index<total)
        physical=image_order[(index-text_tokens).clamp(0,height*width-1)]
        rows,cols=physical//width,physical%width
        r0=torch.where(valid,rows,height).amin(-1)
        r1=torch.where(valid,rows,-1).amax(-1)
        c0=torch.where(valid,cols,width).amin(-1)
        c1=torch.where(valid,cols,-1).amax(-1)
    dr=torch.maximum(r0[:,None]-r1[None,:],r0[None,:]-r1[:,None]).clamp_min(0)
    dc=torch.maximum(c0[:,None]-c1[None,:],c0[None,:]-c1[:,None]).clamp_min(0)
    maxdr=torch.maximum((r0[:,None]-r1[None,:]).abs(),(r1[:,None]-r0[None,:]).abs())
    maxdc=torch.maximum((c0[:,None]-c1[None,:]).abs(),(c1[:,None]-c0[None,:]).abs())
    radius2=torch.tensor(radii,device=device)[:,None,None].square()
    has_text=start<text_tokens;only_text=end<=text_tokens
    if radius_xy is None:
        near=(dr.square()+dc.square())[None]<radius2
        all_near=(maxdr.square()+maxdc.square())[None]<radius2
    else:
        rx,ry=radius_xy
        near=((dr.float()/ry).square()+(dc.float()/rx).square()<1.)[None].expand(len(radii),-1,-1)
        all_near=((maxdr.float()/ry).square()+(maxdc.float()/rx).square()<1.)[None].expand(len(radii),-1,-1)
    possible=has_text[None,:,None]|has_text[None,None,:]|near
    full=only_text[None,:,None]|only_text[None,None,:]|all_near
    # Keep padded tails partial even though flex also checks sequence lengths.
    complete=start+block_size<=total
    full=full & complete[None,:,None] & complete[None,None,:] & possible
    return possible & ~full,full


def rectangular_support(height,width,text_tokens,radii,block_size,device,image_order=None,global_tokens=0,radius_xy=None):
    partial,full=block_support(height,width,text_tokens,radii,block_size,device,image_order,radius_xy)
    if not global_tokens:return partial,full
    n=text_tokens+height*width
    columns=(n+global_tokens+block_size-1)//block_size
    padding=columns-partial.shape[-1]
    possible=F.pad(partial|full,(0,padding));full=F.pad(full,(0,padding))
    qstart=torch.arange(partial.shape[-2],device=device)*block_size
    kstart=torch.arange(columns,device=device)*block_size
    # A non-aligned last original KV block can also contain pooled tokens.
    has_image=(qstart+block_size>text_tokens)&(qstart<n)
    has_pool=(kstart+block_size>n)&(kstart<n+global_tokens)
    possible=possible|(has_image[:,None]&has_pool[None,:])[None]
    all_pool=((qstart>=text_tokens)&(qstart+block_size<=n))[:,None]&(
        (kstart>=n)&(kstart+block_size<=n+global_tokens))[None,:]
    full=full|all_pool[None]
    return possible&~full,full


def build_block_mask(height,width,text_tokens,radii,block_size,device,image_order=None,global_tokens=0,radius_xy=None):
    partial,full=rectangular_support(height,width,text_tokens,radii,block_size,device,image_order,global_tokens,radius_xy)
    def indices(support):
        return (support.sum(-1,dtype=torch.int32)[:,None].contiguous(),
                torch.argsort(support.to(torch.int32),dim=-1,descending=True,stable=True)[:,None].to(torch.int32).contiguous())
    counts,index=indices(partial);full_counts,full_index=indices(full)
    n=text_tokens+height*width
    return BlockMask.from_kv_blocks(counts,index,full_counts,full_index,
        BLOCK_SIZE=block_size,mask_mod=mask_function(height,width,text_tokens,radii,device,image_order,global_tokens,radius_xy),
        seq_lengths=(n,n+global_tokens))


def pool_image_tokens(x,height,width,factor,inverse=None,head_chunk=4):
    """Uniform spatial pooling in row-major order, accumulated in fp32.

    Input is image K AFTER RoPE, or image V, following official CLEAR's
    ordering. No second RoPE is applied. Learned spatial pooling weights
    are replaced by fixed uniform weights for this inference-only experiment.
    """
    if factor<2 or height%factor or width%factor:
        raise ValueError('Pooled CLEAR KV requires factor >1 dividing both image dimensions')
    if x.shape[-2]!=height*width or head_chunk<1:
        raise ValueError('Invalid image KV shape or head chunk')
    pieces=[]
    for start in range(0,x.shape[1],head_chunk):
        block=x[:,start:start+head_chunk]
        if inverse is not None:block=block.index_select(2,inverse)
        b,h,_,d=block.shape
        block=block.float().reshape(b,h,height//factor,factor,width//factor,factor,d)
        pieces.append(block.mean(dim=(3,5)).flatten(2,3).to(x.dtype))
    return torch.cat(pieces,dim=1)


class ClearAttention:
    def __init__(self,cfg):
        self.cfg=cfg;self.cache=OrderedDict();self.order_cache=OrderedDict();self.compiled=None
        self.build_seconds=0.;self.cache_hits=0;self.cache_misses=0;self.calls=0
        self.downsample_calls=0

    def permutation(self,height,width,device):
        if self.cfg.token_order=='row_major':return None,None
        key=(height,width,tuple(self.cfg.tile_size),str(device))
        if key not in self.order_cache:
            order=image_permutation(height,width,self.cfg.tile_size,device)
            self.order_cache[key]=(order,torch.argsort(order))
            if len(self.order_cache)>self.cfg.mask_cache_size:self.order_cache.popitem(last=False)
        self.order_cache.move_to_end(key)
        return self.order_cache[key]

    def _mask(self,height,width,text_tokens,radii,device,global_tokens=0):
        radius_xy=getattr(self.cfg,'radius_xy',None)
        key=(height,width,text_tokens,tuple(radii),str(device),self.cfg.block_size,self.cfg.token_order,tuple(self.cfg.tile_size),global_tokens,
             None if radius_xy is None else tuple(radius_xy))
        if key in self.cache:
            self.cache_hits+=1;self.cache.move_to_end(key);return self.cache[key]
        start=time.perf_counter()
        order,_=self.permutation(height,width,device)
        mask=build_block_mask(height,width,text_tokens,radii,self.cfg.block_size,device,order,global_tokens,radius_xy)
        self.build_seconds+=time.perf_counter()-start;self.cache_misses+=1
        self.cache[key]=mask
        if len(self.cache)>self.cfg.mask_cache_size:self.cache.popitem(last=False)
        return mask

    def __call__(self,q,k,v,*,height,width,text_tokens,radii):
        n=text_tokens+height*width
        if q.shape!=k.shape or q.shape!=v.shape or q.shape[0]!=len(radii) or q.shape[-2]!=n:
            raise ValueError('CLEAR expects [B,heads,text+image,dim] without injected reference KV')
        self.calls+=1
        global_tokens=0
        if self.cfg.down_factor>1:
            _,inverse=self.permutation(height,width,q.device)
            kwargs=dict(height=height,width=width,factor=self.cfg.down_factor,
                        inverse=inverse,head_chunk=self.cfg.down_head_chunk)
            pooled_k=pool_image_tokens(k[:,:,text_tokens:],**kwargs)
            pooled_v=pool_image_tokens(v[:,:,text_tokens:],**kwargs)
            global_tokens=pooled_k.shape[-2]
            k=torch.cat((k,pooled_k),dim=2);v=torch.cat((v,pooled_v),dim=2)
            self.downsample_calls+=1
        if self.cfg.backend=='dense':
            if n+global_tokens>self.cfg.max_dense_tokens:raise ValueError('Dense CLEAR reference exceeds max_dense_tokens')
            b=torch.arange(len(radii),device=q.device)[:,None,None]
            indices=torch.arange(n,device=q.device)
            order,_=self.permutation(height,width,q.device)
            keys=torch.arange(n+global_tokens,device=q.device)
            allowed=mask_function(height,width,text_tokens,radii,q.device,order,global_tokens,getattr(self.cfg,'radius_xy',None))
            mask=allowed(b,0,indices[None,:,None],keys[None,None,:])[:,None]
            return F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        if q.device.type!='cuda':raise ValueError('Flex CLEAR requires CUDA; use dense only for small correctness tests')
        mask=self._mask(height,width,text_tokens,radii,q.device,global_tokens)
        if self.compiled is None:
            self.compiled=torch.compile(flex_attention,dynamic=False)
        return self.compiled(q,k,v,block_mask=mask)

    def scope(self,**layout):return ClearAttentionMode(self,layout)


class ClearAttentionMode(TorchFunctionMode):
    def __init__(self,attention,layout):self.attention=attention;self.layout=layout
    def __torch_function__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func is F.scaled_dot_product_attention:
            q,k,v=args[:3]
            # FLUX invokes an empty reference branch even in text-to-image mode.
            if q.shape[-2]==0:return torch.empty_like(q)
            if (len(args)>3 and args[3] is not None) or kwargs.get('attn_mask') is not None:
                raise ValueError('Cannot combine CLEAR with an external attention mask')
            if (len(args)>4 and args[4]!=0) or kwargs.get('dropout_p',0)!=0 or kwargs.get('is_causal',False):
                raise ValueError('CLEAR proposals require noncausal, dropout-free attention')
            if kwargs.get('scale') is not None or kwargs.get('enable_gqa',False):
                raise ValueError('Unsupported attention scaling/GQA in CLEAR proposal')
            return self.attention(q,k,v,**self.layout)
        return func(*args,**kwargs)
