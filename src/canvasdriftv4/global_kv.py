"""Read-only, prompt-conditioned image KV from a dilated current Tweedie view.

Extraction uses ordinary joint text/image attention at t=0, not the reference-
only causal branch. Keys are QK-normalized and RoPE-rotated exactly once at the
actual sample coordinates. Values are unrotated. No sampled latent is scattered
back into the canvas. Each scale gets its own cache because its coordinates differ.
"""
import torch
from flux2.model import timestep_embedding,apply_rope,causal_attn_fn
from flux2.sampling import batched_prc_img,batched_prc_txt
from .logging_utils import timed


def dilated_tokens(clean,native_side,phase,scale_factor):
    if clean.ndim!=3 or clean.shape[-1]!=clean.shape[-2] or clean.shape[-1]%native_side:
        raise ValueError('Dilated KV requires a square, native-divisible clean canvas')
    stride=clean.shape[-1]//native_side
    if len(phase)!=2 or any(type(v) is not int or not 0<=v<stride for v in phase):
        raise ValueError('Dilated phase must lie within the stride')
    if scale_factor<=0:raise ValueError('scale_factor must be positive')
    a,b=phase
    view=clean[:,a::stride,b::stride].detach()
    tokens,ids=batched_prc_img(view[None])
    ids=ids.float()
    ids[...,1]=(ids[...,1]*stride+a)/scale_factor
    ids[...,2]=(ids[...,2]*stride+b)/scale_factor
    return tokens,ids


@torch.no_grad()
def extract_global_kv(model,x,ids,context,context_ids):
    """Normal full-prompt forward, caching only image KV at every attention layer."""
    times=torch.zeros(x.shape[0],device=x.device,dtype=x.dtype)
    vec=model.time_in(timestep_embedding(times,256))
    if model.use_guidance_embed:
        vec=vec+model.guidance_in(timestep_embedding(torch.ones_like(times),256))
    mi=model.double_stream_modulation_img(vec);mt=model.double_stream_modulation_txt(vec)
    ms,_=model.single_stream_modulation(vec)
    img=model.img_in(x);txt=model.txt_in(context);nt=txt.shape[1]
    pe=model.pe_embedder(ids);pt=model.pe_embedder(context_ids)
    cache={'double_blocks':[],'single_blocks':[],'num_ref_tokens':x.shape[1]}
    for block in model.double_blocks:
        q,k,v,pe_full,_,mods=block._prepare_qkv(img,txt,pe,pt,mi,mt)
        q,k=apply_rope(q,k,pe_full)
        cache['double_blocks'].append({'k_ref':k[:,:,nt:].clone(),'v_ref':v[:,:,nt:].clone()})
        attn=causal_attn_fn(q,k,v,nt,0)
        img,txt=block._apply_residuals(img,txt,attn[:,nt:],attn[:,:nt],mods)
    hidden=torch.cat((txt,img),dim=1);pe_full=torch.cat((pt,pe),dim=2)
    for block in model.single_blocks:
        q,k,v,mlp,gate=block._qkv(hidden,ms)
        q,k=apply_rope(q,k,pe_full)
        cache['single_blocks'].append({'k_ref':k[:,:,nt:].clone(),'v_ref':v[:,:,nt:].clone()})
        hidden=block._out(hidden,causal_attn_fn(q,k,v,nt,0),mlp,gate)
    return cache


def expand_cache(cache,batch):
    result={'num_ref_tokens':cache['num_ref_tokens']}
    for kind in ('double_blocks','single_blocks'):
        result[kind]=[{key:value.expand(batch,-1,-1,-1) for key,value in layer.items()} for layer in cache[kind]]
    return result


@torch.no_grad()
def prepare_global_cache(pipe,prompt,step,level):
    from .progressive import FullViewAttention
    from contextlib import nullcontext
    cfg=pipe.cfg;den=pipe.den;clean=getattr(pipe,'_current_tweedie',None)
    if clean is None or clean.shape[-2:]!=(cfg.base_cfg.side,cfg.base_cfg.side):
        raise RuntimeError('Global KV requires this step\'s full-resolution Tweedie clean')
    factor=cfg.scale_factor(level)
    tokens,ids=dilated_tokens(clean,cfg.base_cfg.R,cfg.candidate_global_kv.phase,factor)
    tokens=tokens.to(device=den.device,dtype=den.dtype)
    context,context_ids=batched_prc_txt(prompt.to(device=den.device,dtype=den.dtype))
    pipe._report(f'    global KV: dilated Tweedie, level {level}, {tokens.shape[1]} image tokens, t=0, full prompt')
    with timed(pipe.log,'global_kv_extract',pipe.device,hr=step,level=level):
        with FullViewAttention() if pipe.device.type=='cuda' else nullcontext():
            cache=extract_global_kv(den.model,tokens,ids,context,context_ids)
    if not all(torch.isfinite(value).all() for kind in ('double_blocks','single_blocks') for layer in cache[kind] for value in layer.values()):
        raise RuntimeError('Non-finite global KV cache')
    pipe.log['global_kv_forward_calls']=pipe.log.get('global_kv_forward_calls',0)+1
    pipe.log.setdefault('global_kv_caches',[]).append(dict(
        step=step,source_step=step,source='current_tweedie',level=level,source_size=cfg.output_size,
        phase=list(cfg.candidate_global_kv.phase),stride=cfg.base_cfg.zoom,scale_factor=factor,
        tokens=tokens.shape[1],t=0.,prompt='full',ids_min=ids[0,:,1:3].amin(0).tolist(),
        ids_max=ids[0,:,1:3].amax(0).tolist(),double_blocks=len(cache['double_blocks']),
        single_blocks=len(cache['single_blocks']),rotated=True,finite=True))
    return cache


@torch.no_grad()
def predict_with_global_kv(pipe,latents,t,prompt,views,cache):
    from .progressive import FullViewAttention
    from contextlib import nullcontext
    den=pipe.den;batch,channels,height,width=latents.shape
    if batch!=len(views):raise ValueError('A true window origin is required for each candidate')
    tokens,ids=batched_prc_img(latents.to(device=den.device,dtype=den.dtype));ids=ids.float()
    for i,view in enumerate(views):
        ids[i,:,1]+=view.r;ids[i,:,2]+=view.c
    context=prompt.expand(batch,-1,-1) if prompt.shape[0]==1 else prompt
    context,context_ids=batched_prc_txt(context.to(device=den.device,dtype=den.dtype))
    times=torch.full((batch,),t,device=den.device,dtype=den.dtype)
    with FullViewAttention() if pipe.device.type=='cuda' else nullcontext():
        velocity=den.model.forward_kv_cached(
            x=tokens,x_ids=ids,timesteps=times,ctx=context,ctx_ids=context_ids,
            guidance=torch.ones_like(times),kv_cache=expand_cache(cache,batch))
    den.velocity_forward_calls+=1;den.velocity_view_predictions+=batch
    pipe.log['kv_window_predictions']=pipe.log.get('kv_window_predictions',0)+batch
    return velocity.transpose(1,2).reshape(batch,channels,height,width).float()
