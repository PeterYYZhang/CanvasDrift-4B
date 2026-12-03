"""Optional MID-to-HR continuation using the unchanged V4 dual-drift step."""
from copy import deepcopy
from contextlib import nullcontext
from torch.overrides import TorchFunctionMode
from torch.nn.attention import sdpa_kernel,SDPBackend
from dataclasses import fields
import math
import torch
import torch.nn.functional as F
from canvasdrift_common.latent_ops import resize_clean_latent,lift_noise,noise_down,hr_schedule,resample_weights,consensus_step
from canvasdrift_common.canvas import down
from canvasdrift_common.tiling import View
from .reference import handoff_and_reference,noise
from .global_drift import reference_features,needs_global_features
from .logging_utils import Artifacts,timed
from .runtime import decode_with_policy
from .resolution_ops import resize_signal,resize_noise,resize_noise_coefficients,ThreeKBaseConfig,StageScaleOperators
from .scale_ops import ScaleOperators


def stage_config(cfg,size,hr_index=0):
    stage=deepcopy(cfg)
    stage.progressive.enabled=False
    stage.progressive.stage_sizes=None
    stage.output_size=size
    if size==cfg.output_size and cfg.progressive.hr_global_budget_ratio is not None:
        stage.global_.budget_ratio=cfg.progressive.hr_global_budget_ratio
    if size==cfg.output_size and cfg.progressive.hr_global_budget_ratios is not None:
        stage.global_.budget_ratio=cfg.progressive.hr_global_budget_ratios[hr_index]
    zoom=size//cfg.base_cfg.base_res
    levels=2 if zoom==3 else zoom.bit_length()-1
    stage.scales.alpha_coarse=cfg.scales.alpha_coarse[:levels]
    if zoom==1 and getattr(cfg,'_allows_boundary_mid',lambda:False)():
        # The public multiscale root is validated. Like the 3x stage below,
        # this internal native stage lies outside the shared HR config's zooms.
        stage.base_cfg.zoom=1
        return stage
    if zoom==3:
        # The public root is validated; only this internal stage permits zoom=3.
        stage.base_cfg=ThreeKBaseConfig(**{f.name:deepcopy(getattr(cfg.base_cfg,f.name)) for f in fields(cfg.base_cfg)})
        stage.base_cfg.zoom=3
        return stage
    return stage.resolve()


@torch.no_grad()
def noise_coefficients(eta,factor,space):
    """Orthonormal low-frequency coefficients of the fixed final noise field."""
    if factor==1:return eta
    physical=F.pixel_shuffle(eta[None],2) if space=='physical' else eta[None]
    low=factor*F.avg_pool2d(physical,factor)
    return (F.pixel_unshuffle(low,2) if space=='physical' else low)[0]


@torch.no_grad()
def lift_consensus(z,clean,t,eta,ae,*,signal_mode,noise_space,signal_resizer=None):
    if not 0<t<=1 or z.shape!=clean.shape:
        raise ValueError('lifting needs a positive-time state and matching clean canvas')
    if eta.shape[-1]<z.shape[-1]:raise ValueError('lifting cannot shrink the canvas')
    estimated_noise=(z-(1-t)*clean)/t
    resize=resize_signal if signal_resizer is None else signal_resizer
    high_clean=resize(clean,eta.shape[-1],ae,signal_mode).float()
    high_noise=resize_noise(estimated_noise,eta,noise_space)
    return ((1-t)*high_clean+t*high_noise).detach(),high_clean.detach()


def bind_stage(pipe,cfg,full_cfg,probe_noise):
    """Keep absolute-scale probe noise and cumulative forward counters fixed."""
    pipe.cfg=cfg;pipe.features.cfg=cfg
    pipe.ops=(StageScaleOperators(pipe.den.ae,cfg.scale_ops,[1,2,3]) if cfg.base_cfg.zoom==3
              else ScaleOperators(pipe.den.ae,cfg.scale_ops))
    levels={l:resize_noise_coefficients(probe_noise,cfg.base_cfg.side//cfg.scale_factor(l),'packed')
            for l in range(cfg.base_cfg.L+1)}
    for probe in (pipe.features.local,pipe.features.global_probe):
        probe._noise_levels=dict(levels)



def progressive_schedule(native,cfg,total):
    """Keep LR unchanged; optionally move the MID boundary without re-noising.

    MID intervals interpolate between the LR handoff and the chosen boundary.
    HR resamples the remaining native knots below that boundary by step index.
    """
    original=hr_schedule(native,cfg.lr_steps,total)
    handoff=cfg.progressive.mid_handoff_t
    if handoff is None:return original
    start=original[0];mid_count=total-cfg.hr_steps
    if mid_count<1 or not 0<handoff<start:
        raise ValueError('MID boundary must leave positive descending MID and HR intervals')
    # Preserve exact native knots when YAML specifies their rounded display value.
    handoff=next((float(v) for v in native if 0<v<start and math.isclose(v,handoff,rel_tol=0,abs_tol=1e-6)),float(handoff))
    prefix=resample_weights([start,handoff],mid_count+1)
    tail=[handoff]+[float(v) for v in native[cfg.lr_steps+1:] if v<handoff]
    times=prefix[:-1]+resample_weights(tail,cfg.hr_steps+1)
    if any(a<=b for a,b in zip(times,times[1:])) or times[-1]!=0:
        raise ValueError('Progressive schedule must strictly decrease to zero')
    return times


class FullViewAttention(TorchFunctionMode):
    """Force Flash for actual attention; permit FLUX's empty reference branch.

    This thread-local dispatch scope changes no shared model code or defaults.
    """
    def __init__(self):
        super().__init__();self.flash_calls=0;self.empty_calls=0

    def __torch_function__(self,func,types,args=(),kwargs=None):
        kwargs={} if kwargs is None else kwargs
        if func is F.scaled_dot_product_attention:
            q=args[0] if args else kwargs['query']
            k=args[1] if len(args)>1 else kwargs['key']
            empty=q.shape[-2]==0 or k.shape[-2]==0
            if empty:self.empty_calls+=1
            else:self.flash_calls+=1
            with sdpa_kernel(SDPBackend.MATH if empty else SDPBackend.FLASH_ATTENTION):
                return func(*args,**kwargs)
        return func(*args,**kwargs)


@torch.no_grad()
def current_full_reference(pipe,z,t,prompt,h):
    """One full-resolution clean prediction; never updates the sampling state.

    CUDA requires Flash SDPA so an unsupported full view fails explicitly,
    rather than silently materializing quadratic attention or shrinking the view.
    """
    pipe._report(f'  full-canvas reference at {pipe.cfg.output_size}px, t={t:.6f}')
    before=pipe.den.velocity_view_predictions
    backend=FullViewAttention() if pipe.device.type=='cuda' else nullcontext()
    with timed(pipe.log,'full_reference_prediction',pipe.device,hr=h,size=pipe.cfg.output_size):
        specialized=getattr(pipe,'_full_reference_velocity',None)
        use_specialized=specialized is not None and getattr(pipe,'use_fast_tweedie',False)
        if use_specialized:
            velocity=specialized(z[None],t,prompt)[0].float()
        else:
            with backend:
                velocity=pipe.den.predict_velocity(z[None],t,prompt)[0].float()
        if pipe.device.type=='cuda' and not use_specialized and backend.flash_calls==0:
            raise RuntimeError('Full-view prediction did not execute Flash Attention')
        clean=z.float()-t*velocity
        if not torch.isfinite(clean).all():
            raise RuntimeError('Non-finite full-canvas global reference')
        reference=(clean if pipe.cfg.global_.input_resolution=='full'
                   else pipe.ops.down_state(clean,pipe.cfg.base_cfg.L)).detach()
    calls=pipe.den.velocity_view_predictions-before
    if calls!=1:raise RuntimeError('Full-canvas reference must use exactly one velocity prediction')
    pipe.log['global_reference_velocity_evals']=pipe.log.get('global_reference_velocity_evals',0)+calls
    pipe.log.setdefault('full_reference_predictions',[]).append(dict(
        step=h,size=pipe.cfg.output_size,packed_side=z.shape[-1],t=float(t),
        reference_input_mode=pipe.cfg.global_.input_resolution,reference_packed_side=reference.shape[-1],
        finite=True,predictions=calls,attention_backend='flash' if pipe.device.type=='cuda' else 'cpu',
        implementation=pipe.cfg.clear.tweedie_backend if use_specialized else 'eager',
        flash_calls=(len(pipe.den.model.double_blocks)+len(pipe.den.model.single_blocks)
                     if use_specialized else backend.flash_calls) if pipe.device.type=='cuda' else 0,
        empty_attention_calls=backend.empty_calls if pipe.device.type=='cuda' else 0,
        seconds=pipe.log['timings'][-1]['seconds'],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(pipe.device) if pipe.device.type=='cuda' else None))
    return reference


def run_progressive(pipe,prompt,seed):
    cfg=pipe.cfg;b=cfg.base_cfg;pg=cfg.progressive
    seed=b.seed if seed is None else seed
    reuse_previous_clean=getattr(pipe,"reuse_previous_clean",False)
    sizes=pg.stage_sizes or [pg.mid_size]*pg.mid_steps+[cfg.output_size]*cfg.hr_steps
    mid=stage_config(cfg,sizes[0])
    total=len(sizes);mid_count=total-cfg.hr_steps
    global_active=[needs_global_features(stage_config(cfg,size,max(0,h-mid_count)))
                   for h,size in enumerate(sizes)]
    global_needed=any(global_active)
    pipe.den.reset_counters()
    pipe.log={'version':cfg.version,'config':cfg.to_dict(),'p_updates':False,'hr_view_predictions':0,
              'view_counts':{},'model_times':{},'hr_time_steps':0,'mid_time_steps':0,'canvas_time_steps':0,
              'iterations':[],'vae_encode_calls':0,'global_backwards':0,'resolution_steps':[],
              'global_reference_velocity_evals':0,
              'candidate_prompt_by_level':{l:cfg.finest_candidate_prompt if l==0 else 'full'
                  for l in range(getattr(cfg,'proposal_level_count',lambda:b.L+1)())}}
    artifacts=Artifacts(cfg,getattr(pipe,'artifact_prefix',f'progressive_seed{seed}'))
    probe_noise=noise(pipe.den,seed,'feature_probe',b.side)
    try:
        with torch.no_grad():
            emb=pipe.den.encode_prompt(prompt)
            empty_prompt=(pipe.den.encode_prompt('') if cfg.finest_candidate_prompt=='empty' or pg.final_candidate_prompt=='empty' or pg.hr_candidate_prompt=='empty' else None)
            pipe._candidate_prompts=({0:empty_prompt} if cfg.finest_candidate_prompt=='empty' else None)
            eta=noise(pipe.den,seed,'handoff_noise',b.side)
            eta_mid=resize_noise_coefficients(eta,mid.base_cfg.side,b.noise_lift)
            handoff=getattr(pipe,'_handoff_and_reference',handoff_and_reference)
            z,c,reference,native,lr_clean=handoff(pipe.den,mid,emb,seed,handoff_noise=eta_mid,return_lr_clean=True)
            pipe.log['lr_velocity_evals']=pipe.den.velocity_view_predictions
            recorder=getattr(pipe,'_record_stage',None)
            if recorder is not None:
                recorder('00_initial_noise' if cfg.lr_steps==0 else '00_lr1_clean',lr_clean,t=native[cfg.lr_steps],t_next=None)
            # The first stage has no preceding HR Tweedie: retain the LR handoff anchor.
            pipe.features.start_run(emb,probe_noise)
            anchor=None
            if cfg.anchor.enabled:
                initial_full=resize_clean_latent(lr_clean,b.side//lr_clean.shape[-1],pipe.den.ae,mode=b.signal_lift)
                a=(pipe.ops.down_state(initial_full,b.L) if cfg.anchor.op=='smooth' else down(initial_full,b.L)).detach()
                fa=pipe.features.local.for_views(a[None],b.L,[View(b.L,0,0,0)])[0].detach()
                anchor=(a,fa)
            ref=reference_features(reference,pipe.features,cfg) if global_needed and pg.hr_global_reference!='current_full' else None
        times=progressive_schedule(native,cfg,total)
        pipe.log.update(native_schedule=native,canvas_schedule=times,mid_schedule=times[:mid_count+1],hr_schedule=times[mid_count:])
        betas=resample_weights(cfg.anchor.beta,total);fine=resample_weights(cfg.scales.alpha_fine,total)
        ref_source='lr' if ref is not None else 'disabled'
        rolling_anchor=cfg.anchor.enabled and cfg.anchor.source=='previous_tweedie'
        previous_tweedie=None
        for h,(t,t_next) in enumerate(zip(times,times[1:])):
            is_mid=sizes[h]!=cfg.output_size
            override=pg.hr_global_budget_ratio is not None or pg.hr_global_budget_ratios is not None
            stage=(stage_config(cfg,sizes[h],max(0,h-mid_count)) if is_mid or override else cfg)
            reuse_step_clean=getattr(pipe,"reuse_clean_at_step",lambda h:reuse_previous_clean)(h)
            step_reference=None
            anchor_image=None
            if rolling_anchor and h>0:
                # Operators still belong to the PREVIOUS stage. Reduce its full clean
                # prediction directly to native size, without lifting it to the new canvas.
                # Neither the current step's prediction nor its optimized C is an anchor.
                with torch.no_grad():
                    if previous_tweedie is None:
                        raise RuntimeError('Missing previous-step Tweedie for rolling anchor')
                    anchor_image=(pipe.ops.down_state(previous_tweedie,pipe.cfg.base_cfg.L)
                                  if cfg.anchor.op=='smooth' else
                                  F.avg_pool2d(previous_tweedie[None],pipe.cfg.base_cfg.zoom)[0]).detach()
                    if anchor_image.shape[-2:]!=(b.R,b.R):
                        raise RuntimeError('Previous Tweedie anchor must map to the native grid')
            refresh_reference=(pg.hr_global_reference=='mid' and h==mid_count
                               or pg.hr_global_reference=='previous' and h>0)
            if refresh_reference and cfg.global_.enabled:
                # Capture the previous stage's optimized clean prediction BEFORE lifting.
                # The previous stage operators map it to the native reference grid.
                with torch.no_grad():
                    step_reference=pipe.ops.down_state(c,pipe.cfg.base_cfg.L).detach().clone()
            if h>0 and sizes[h]!=sizes[h-1]:
                tag=f'progressive_lift_{sizes[h-1]}_{sizes[h]}' if pg.stage_sizes is not None else 'handoff_noise'
                # Additional non-nested transitions use independent fixed-seed noise.
                transition_eta=noise(pipe.den,seed,tag,stage.base_cfg.side) if pg.stage_sizes is not None else eta
                with timed(pipe.log,'mid_to_hr_lifting',pipe.device,hr=h):
                    z,c=lift_consensus(z,c,t,transition_eta,pipe.den.ae,signal_mode=b.signal_lift,noise_space=b.noise_lift,
                                       signal_resizer=getattr(pipe,'_resize_lift_signal',None))
                pipe.log.setdefault('resolution_lifts',[]).append(dict(from_size=sizes[h-1],to_size=sizes[h],t=t,noise_seed_tag=tag))
                if not is_mid:pipe.log['mid_to_hr_time']=t
            bind_stage(pipe,stage,cfg,probe_noise)
            if anchor_image is not None:
                with torch.no_grad():
                    # Probe on the CURRENT coarse grid, with its position IDs and noise.
                    anchor_feature=pipe.features.local.for_views(
                        anchor_image[None],stage.base_cfg.L,[View(stage.base_cfg.L,0,0,0)])[0].detach()
                    anchor=(anchor_image,anchor_feature)
            if anchor is not None:
                pipe.log.setdefault('anchor_updates',[]).append(dict(
                    refreshed_at_step=h,source=('previous_drift_clean' if reuse_previous_clean else 'previous_tweedie') if rolling_anchor and h>0 else 'lr_handoff',
                    source_step=h-1 if rolling_anchor and h>0 else -1,
                    source_size=sizes[h-1] if rolling_anchor and h>0 else lr_clean.shape[-1]*16,
                    source_t=times[h-1] if rolling_anchor and h>0 else native[cfg.lr_steps],
                    packed_side=anchor[0].shape[-1],beta=betas[h],op=cfg.anchor.op,frozen_within_step=True))
            # Predict references for the gradient, rolling anchor, or hard structure gate.
            need_anchor_prediction=rolling_anchor and h<total-1
            need_coarse_prediction=cfg.local.coarse_candidate_source=='current_tweedie'
            if pg.hr_global_reference=='current_full' and (cfg.global_.enabled or need_anchor_prediction or cfg.local.structure_gate.enabled or need_coarse_prediction or cfg.candidate_global_kv.enabled or cfg.optim.clean_init=='current_tweedie'):
                if reuse_step_clean:
                    # After Euler consensus, reusing its effective velocity gives
                    # exactly this previous optimized clean. A resolution change
                    # has already lifted clean and completed the noise separately.
                    step_reference=c.detach().clone()
                    pipe.log.setdefault("clean_reference_updates",[]).append(dict(
                        step=h,source="lr_handoff" if h==0 else "previous_drift_clean",
                        source_step=h-1,source_size=b.base_res if h==0 else sizes[h-1],
                        size=sizes[h],t=float(t),extra_velocity_predictions=0))
                    pipe._report("  reference reused from previous clean; no full-view velocity prediction")
                else:
                    reference_predictor=getattr(pipe,'_current_clean_reference',None)
                    step_reference=(reference_predictor(z,t,emb,h) if reference_predictor is not None
                                    else current_full_reference(pipe,z,t,emb,h))
            # A MID/previous reference can be reused by a later active stage.
            # Preserve that cache even if its creation stage has zero budget.
            cache_for_later=(pg.hr_global_reference!='current_full' and any(global_active[h+1:]))
            if step_reference is not None and (needs_global_features(stage) or cache_for_later):
                # Probe under HR settings/noise/position IDs, exactly like the HR query.
                with timed(pipe.log,'step_reference_features',pipe.device,hr=h):
                    ref=reference_features(step_reference,pipe.features,stage)
                ref_source=pg.hr_global_reference
                entry=dict(source={'mid':'mid_clean_canvas','previous':'previous_clean_canvas',
                                   'current_full':'current_full_prediction'}[ref_source],
                           source_step=h if ref_source=='current_full' else h-1,
                           size=sizes[h] if ref_source=='current_full' else sizes[h-1],
                           handoff_time=t,refreshed_at_step=h,frozen=True)
                pipe.log['hr_global_reference']=entry
                pipe.log.setdefault('global_reference_updates',[]).append(entry)
            all_empty=(h==total-1 and pg.final_candidate_prompt=='empty' or not is_mid and pg.hr_candidate_prompt=='empty')
            level_count=getattr(stage,'proposal_level_count',lambda:stage.base_cfg.L+1)()
            prompt_modes={l:'empty' if all_empty or l==0 and cfg.finest_candidate_prompt=='empty' else 'full'
                          for l in range(level_count)}
            pipe._candidate_prompts={l:empty_prompt for l,mode in prompt_modes.items() if mode=='empty'} or None
            pipe.log.setdefault('candidate_prompt_by_step',{})[h]=prompt_modes
            label='MID' if is_mid else 'HR'
            pipe._report(f'{label} canvas {h+1}/{total} at {stage.output_size}px: {t:.6f} -> {t_next:.6f}; global budget={stage.global_.budget_ratio:g}, reference={ref_source}; candidate prompts={prompt_modes}')
            # Fixed for this outer step, independent of feature-gradient global.enabled.
            pipe._structure_reference_source='previous_clean' if reuse_step_clean else 'current_full_tweedie'
            pipe._structure_reference=step_reference if cfg.local.structure_gate.enabled else None
            pipe._current_tweedie=step_reference if need_coarse_prediction or cfg.candidate_global_kv.enabled else None
            if cfg.optim.clean_init=='current_tweedie':
                # z_t and the candidate inputs stay fixed. Replace only the clean
                # optimization seed; do not carry interpolation artifacts into C.
                if step_reference is None or step_reference.shape!=c.shape:
                    raise RuntimeError('Clean initialization needs the current full Tweedie')
                c=step_reference.detach().clone()
                pipe.log.setdefault('clean_initializations',[]).append(dict(
                    step=h,source='previous_clean' if reuse_step_clean else 'current_tweedie',source_step=h-1 if reuse_step_clean else h,t=float(t),
                    size=stage.output_size,extra_velocity_predictions=0))
                pipe._report('  clean canvas initialized from '+('previous clean' if reuse_step_clean else 'current Tweedie')+'; noisy state unchanged')
            c=pipe._drift_step(z,c,t,h,emb,seed,anchor,ref,betas[h],fine[h],artifacts)
            if need_anchor_prediction:
                previous_tweedie=(c if reuse_previous_clean else step_reference).detach()
            recorder=getattr(pipe,'_record_stage',None)
            effective_velocity=((z-c)/t if recorder is not None and getattr(pipe,'save_stages',False) else None)
            advance=getattr(pipe,'_advance_state',consensus_step)
            z=advance(z,c,t,t_next)
            if recorder is not None:
                recorder(f'{h+1:02d}_{stage.output_size}px_after_drift',c,t=t,t_next=t_next,
                         state=z,velocity=effective_velocity)
            pipe.log['mid_time_steps' if is_mid else 'hr_time_steps']+=1
            pipe.log['canvas_time_steps']+=1
            pipe.log['resolution_steps'].append(dict(stage=label,size=stage.output_size,t=t,t_next=t_next,levels=level_count,
                                                     global_budget_ratio=stage.global_.budget_ratio,mu_enabled=stage.global_.mu.enabled,
                                                     global_reference=ref_source,candidate_prompt_by_level=prompt_modes))
        with timed(pipe.log,'vae_decode',pipe.device):result=decode_with_policy(pipe,z)
        pipe.log.update(decode_calls=pipe.den.decode_calls,feature_forward_calls=pipe.features.forward_calls,
                        local_feature_forward_calls=pipe.features.local.forward_calls,global_feature_forward_calls=pipe.features.global_probe.forward_calls)
        return result
    finally:
        pipe._structure_reference=None
        pipe._structure_reference_source=None
        pipe._current_tweedie=None
        bind_stage(pipe,cfg,cfg,probe_noise)
