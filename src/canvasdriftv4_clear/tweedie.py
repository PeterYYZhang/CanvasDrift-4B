"""No-reference full attention with optional block-level Inductor fusion.

Uses the existing frozen parameters and full attention. No sparse mask, KV
injection, changed RoPE, or alternative sampling/reference computation.
"""
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from flux2.model import apply_rope,timestep_embedding
from flux2.sampling import batched_prc_img,batched_prc_txt


def full_attention(q,k,v):
    y=F.scaled_dot_product_attention(q,k,v,is_causal=False)
    return y.transpose(1,2).reshape(y.shape[0],y.shape[2],-1)


def double_block(block,img,txt,pe,pe_ctx,mod_img,mod_txt):
    q,k,v,pe_full,n,mods=block._prepare_qkv(img,txt,pe,pe_ctx,mod_img,mod_txt)
    q,k=apply_rope(q,k,pe_full)
    attn=full_attention(q,k,v)
    return block._apply_residuals(img,txt,attn[:,n:],attn[:,:n],mods)


def single_block(block,x,pe,mod):
    q,k,v,mlp,gate=block._qkv(x,mod)
    q,k=apply_rope(q,k,pe)
    return block._out(x,full_attention(q,k,v),mlp,gate)


class FullTweedie:
    def __init__(self,den,*,compile_blocks=True):
        self.den=den;self.compile_blocks=compile_blocks
        self.double=double_block;self.single=single_block
        if compile_blocks:
            # Preserve explicit low-precision rounding points; CUDA graphs would
            # retain memory across backbone offload and the full VAE decode.
            options={'emulate_precision_casts':True,'triton.cudagraphs':False}
            self.double=torch.compile(double_block,fullgraph=True,dynamic=False,options=options)
            self.single=torch.compile(single_block,fullgraph=True,dynamic=False,options=options)

    @torch.no_grad()
    def forward(self,x,x_ids,timesteps,ctx,ctx_ids,guidance):
        model=self.den.model
        vec=model.time_in(timestep_embedding(timesteps,256))
        if model.use_guidance_embed:vec=vec+model.guidance_in(timestep_embedding(guidance,256))
        mi=model.double_stream_modulation_img(vec);mt=model.double_stream_modulation_txt(vec)
        ms,_=model.single_stream_modulation(vec)
        img=model.img_in(x);txt=model.txt_in(ctx)
        pe=model.pe_embedder(x_ids);pe_ctx=model.pe_embedder(ctx_ids)
        backend=sdpa_kernel(SDPBackend.FLASH_ATTENTION) if x.is_cuda else nullcontext()
        with backend:
            for block in model.double_blocks:img,txt=self.double(block,img,txt,pe,pe_ctx,mi,mt)
            n=txt.shape[1];img=torch.cat((txt,img),dim=1);pe=torch.cat((pe_ctx,pe),dim=2)
            for block in model.single_blocks:img=self.single(block,img,pe,ms)
        return model.final_layer(img[:,n:],vec)

    @torch.no_grad()
    def predict_velocity(self,latents,t,prompt):
        den=self.den
        if latents.ndim!=4 or latents.shape[0]!=1 or latents.shape[1]!=den.channels or not 0<=t<=1:
            raise ValueError('Full Tweedie expects one packed canvas and t in [0,1]')
        x,ids=batched_prc_img(latents.to(den.device,den.dtype))
        ctx,ctx_ids=batched_prc_txt(prompt.to(den.device,den.dtype))
        times=torch.full((1,),t,device=den.device,dtype=den.dtype)
        v=self.forward(x,ids,times,ctx,ctx_ids,torch.ones_like(times))
        den.velocity_forward_calls+=1;den.velocity_view_predictions+=1
        return v.transpose(1,2).reshape_as(latents).float()
