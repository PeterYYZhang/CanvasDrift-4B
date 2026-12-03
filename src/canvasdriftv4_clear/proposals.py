"""One or two full-resolution velocities from one fixed state, then crop candidates."""
import time
import torch
from flux2.sampling import batched_prc_img,batched_prc_txt
from canvasdrift_common.tiling import View,make_views
from canvasdrift_common.seeds import derive_gen
from canvasdrift_common.canvas import crop_views
from .rope import scaled_rope,chunked_rope,proposal_ntk,rope_options
from .reference_guard import guard_candidates

@torch.no_grad()
def predict_velocity_pair(pipe,z,t,prompt,*,radii=None):
    """Scoped local-attention velocities; an override leaves shared config intact."""
    cfg=pipe.cfg.clear;den=pipe.den
    if z.ndim!=3 or not 0<t<=1:raise ValueError('CLEAR requires a positive-time packed canvas')
    channels,height,width=z.shape
    if cfg.down_factor>1 and (height%cfg.down_factor or width%cfg.down_factor):
        raise ValueError('clear.down_factor must divide the current proposal grid')
    prediction_radii=cfg.radii if radii is None else radii
    if (not isinstance(prediction_radii,list) or len(prediction_radii) not in (1,2)
            or any(type(r) is not int or r<=0 for r in prediction_radii)
            or len(set(prediction_radii))!=len(prediction_radii)):
        raise ValueError('Prediction radii must be one or two distinct positive integers')
    outputs=[];before=pipe.clear_attention.calls
    condition=getattr(pipe,'image_condition',None)
    order,inverse=pipe.clear_attention.permutation(height,width,den.device)
    for start in range(0,len(prediction_radii),cfg.proposal_batch_size):
        radii=prediction_radii[start:start+cfg.proposal_batch_size]
        x=z[None].expand(len(radii),-1,-1,-1).to(device=den.device,dtype=den.dtype)
        if condition is not None:
            # The conditioned path builds both token grids and owns its model
            # forward and attention counters.
            outputs.append(condition.predict(x,t,prompt,radii=radii))
            continue
        tokens,ids=batched_prc_img(x)
        if order is not None:
            tokens=tokens.index_select(1,order)
            ids=ids.index_select(1,order)
        context,context_ids=batched_prc_txt(prompt.expand(len(radii),-1,-1).to(den.device,den.dtype))
        times=torch.full((len(radii),),t,device=den.device,dtype=den.dtype)
        with scaled_rope(den.model,proposal_ntk(cfg,height,width),**rope_options(cfg,height,width,pipe.cfg.base_cfg.R)), chunked_rope(cfg.rope_chunk_tokens), pipe.clear_attention.scope(height=height,width=width,text_tokens=context.shape[1],radii=radii):
            velocity=den.model(x=tokens,x_ids=ids,timesteps=times,ctx=context,ctx_ids=context_ids,guidance=torch.ones_like(times))
        if inverse is not None:velocity=velocity.index_select(1,inverse)
        velocity=velocity.transpose(1,2).reshape(len(radii),channels,height,width).float()
        if not torch.isfinite(velocity).all():raise RuntimeError('Non-finite CLEAR velocity')
        den.velocity_forward_calls+=1;den.velocity_view_predictions+=len(radii)
        outputs.append(velocity)
    if pipe.clear_attention.calls==before and not (condition is not None and max(height,width)<=pipe.cfg.base_cfg.R):
        raise RuntimeError('CLEAR did not intercept model attention')
    return torch.cat(outputs).detach()

@torch.no_grad()
def predict_clean_pair(pipe,z,t,prompt,*,radii=None):
    velocity=predict_velocity_pair(pipe,z,t,prompt,radii=radii)
    return (z[None].float()-t*velocity).detach()

@torch.no_grad()
def predict_candidates(pipe,z,t,h,prompt,seed):
    cfg=pipe.cfg;b=cfg.base_cfg
    if pipe.device.type=='cuda':torch.cuda.synchronize(pipe.device)
    start=time.perf_counter();calls=pipe.den.velocity_forward_calls
    attention_calls=pipe.clear_attention.calls
    clean_pair=predict_clean_pair(pipe,z,t,prompt)
    if pipe.device.type=='cuda':torch.cuda.synchronize(pipe.device)
    seconds=time.perf_counter()-start
    if cfg.clear.reference_guard.enabled:
        reference=getattr(pipe,'_current_tweedie',None)
        if reference is None:raise RuntimeError('Reference guard needs the current full Tweedie')
        clean_pair,guard_weight,guard_stats=guard_candidates(clean_pair,reference,pipe.den.ae,cfg.clear.reference_guard,cfg.numerics.norm_eps)
        pipe.log.setdefault('reference_guard',[]).append(dict(step=h,**guard_stats))
    capture=getattr(pipe,'_capture_clean_proposals',None)
    if capture is not None:capture(clean_pair,h)
    count=len(clean_pair)
    record=dict(step=h,size=cfg.output_size,t=float(t),radii=list(cfg.clear.radii),
        down_factor=cfg.clear.down_factor,
        radius_units='packed_tokens',ntk_factor=proposal_ntk(cfg.clear,*z.shape[-2:]),position_ids='full_canvas',backend=cfg.clear.backend,
        ntk_mode=cfg.clear.ntk_mode,
        token_order=cfg.clear.token_order,tile_size=list(cfg.clear.tile_size),
        predictions=count,model_forward_calls=pipe.den.velocity_forward_calls-calls,
        attention_calls=pipe.clear_attention.calls-attention_calls,seconds=seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(pipe.device) if pipe.device.type=='cuda' else 0)
    pipe.log.setdefault('clear_proposals',[]).append(record)
    pipe.log['hr_view_predictions']+=count
    pipe.log['hr_context_predictions']=pipe.log.get('hr_context_predictions',0)+count
    pipe._report(f'  CLEAR {cfg.output_size}px: radii {cfg.clear.radii}, {count} full proposals, {seconds:.2f}s (first use includes compilation)')
    # Optional candidate-space transform. Model prediction counters above refer
    # only to actual CLEAR calls, even when a cached reference adds another bank.
    prepare=getattr(pipe,'_prepare_drift_proposals',None)
    if prepare is not None:
        clean_pair=prepare(clean_pair,z,t,h,prompt,seed)
        if clean_pair.ndim!=4 or clean_pair.shape[1:]!=z.shape or not torch.isfinite(clean_pair).all():
            raise RuntimeError('Invalid transformed drift proposals')
        count=len(clean_pair)
    views={};candidates={};features={}
    pipe._candidate_detail_cache={}
    gate=cfg.local.structure_gate
    detail_grid=(b.R//gate.detail_pool if cfg.clear.reuse_features and gate.enabled
                 and gate.detail_pool is not None and h>=gate.detail_start_step else None)
    for level in range(b.L+1):
        gen=derive_gen(seed,'v2','shift',h,level,device=pipe.device)
        if level==b.L:unique=[View(level,0,0,0)]
        elif b.zoom==2 and cfg.output_size==cfg.progressive.mid_size and cfg.progressive.mid_window_layout=='fixed_grid':
            unique=make_views(level,b.zoom,b.R,b.latent_cell,None)
        else:unique=make_views(level,b.zoom,b.R,b.latent_cell,gen)
        if level==b.L and cfg.local.coarse_candidate_source=='current_tweedie':
            reference=getattr(pipe,'_current_tweedie',None)
            if reference is None:raise RuntimeError('Missing current Tweedie coarse candidate')
            images=pipe.ops.down_state(reference.float(),level)[None].detach();vlist=unique
            source='previous_clean' if pipe.reuse_clean_at_step(h) else 'current_tweedie'
        else:
            # Both predictions were made at the original t with no pooling of noise.
            # Only CLEAN signals are reduced, using the same physical operator as C.
            scaled=[pipe.ops.down_state(image,level) for image in clean_pair]
            images=torch.cat([crop_views(image,unique,b.R) for image in scaled]).detach()
            vlist=[View(level,v.r,v.c,i) for i,v in enumerate(unique*count)]
            source=(getattr(pipe,'prepared_candidate_source','next_state_window_and_native_rgb') if prepare is not None else
                    'clear_full_pair' if count==2 else 'clear_full_single')
        views[level]=vlist;candidates[level]=images
        if detail_grid is None:
            features[level]=pipe.features.local.for_views(images,level,vlist).detach()
        else:
            pooled=pipe.features.local.for_views_grids(images,level,vlist,[b.features.grid,detail_grid])
            features[level]=pooled[b.features.grid].detach()
            pipe._candidate_detail_cache[level]=pooled[detail_grid].detach()
        pipe.log['view_counts'][h,level]=len(vlist);pipe.log['model_times'][h,level]=float(t)
        pipe.log.setdefault('clear_crop_counts',[]).append(dict(step=h,level=level,source=source,
            unique_windows=len(unique),candidate_crops=len(vlist),extra_velocity_predictions=0))
    return views,candidates,features
