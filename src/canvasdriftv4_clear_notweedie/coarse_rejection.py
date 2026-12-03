"""Reject fine proposal content against the smallest active proposal view.

No initialization, global gradient, or sampler-state update occurs here.
An opt-in callback can retry a rejected proposal against the SAME reference.
The default remaining-rejection policy uses a lifted COARSE CANDIDATE. The repaired
candidate is subsequently mapped to the target time and enters ordinary drift.
This fallback avoids leaving un-denoised noise where every fine proposal fails.
The optional nearest_admitted policy retains intermediate-scale detail while
recursively removing content that failed the same coarse structural check.
"""
from copy import copy
from dataclasses import replace
from pathlib import Path
import torch
import torch.nn.functional as F

from canvasdrift_common.tiling import View
from canvasdriftv4.resolution_ops import resize_signal
from canvasdriftv4.structure_gate import feature_admission,probe_grid


def rejection_enabled_for_step(settings,step):
    if type(step) is not int or step<0:
        raise ValueError('Rejection step must be a nonnegative integer')
    schedule=getattr(settings,'enabled_by_step',None)
    if schedule is not None and step>=len(schedule):
        raise ValueError('Rejection step exceeds its enabled schedule')
    return settings.enabled and (schedule is None or schedule[step])


def thresholds_for_step(settings,step,*,size=None):
    if type(step) is not int or step<0:
        raise ValueError('Rejection step must be a nonnegative integer')
    values=[]
    for name in ('min_cosine','centered_min_cosine'):
        schedule=getattr(settings,name+'_by_step',None)
        if schedule is not None and step>=len(schedule):
            raise ValueError('Rejection step exceeds its threshold schedule')
        values.append(getattr(settings,name) if schedule is None else schedule[step])
    values[0]+=getattr(settings,'min_cosine_offset_by_size',{}).get(size,0.)
    return tuple(values)


def boundary_mode_for_step(settings,step):
    if type(step) is not int or step<0:
        raise ValueError('Rejection step must be a nonnegative integer')
    schedule=settings.boundary_mode_by_step
    if schedule is not None and step>=len(schedule):
        raise ValueError('Rejection step exceeds its boundary schedule')
    return settings.boundary_mode if schedule is None else schedule[step]


def boundary_mode_for_level(settings,step,level):
    if type(level) is not int or level<0:
        raise ValueError('Rejection level must be a nonnegative integer')
    mode=boundary_mode_for_step(settings,step)
    if settings.boundary_scope=='finest' and level!=0:
        return 'feather'
    return mode


@torch.no_grad()
def resize_fallback(pipe,clean,size):
    """Resize a candidate only; integer nearest repeats entire packed tokens.

    The output is a dense raster grid. Its indices determine the coordinates
    in subsequent probes/predictions, so no stored RoPE or token IDs are lifted.
    Sampling-state signal/noise lifting remains independent of this choice.
    """
    mode=pipe.cfg.coarse_rejection.fallback_interpolation
    if mode=='packed_bilinear':
        return resize_signal(clean,size,pipe.den.ae,'packed_bilinear')
    if mode=='physical_bilinear':
        # Interpolate the unpacked physical latent, then normalize/repack. This
        # affects repaired candidates only; sampling signal/noise lifts retain
        # their own independent configuration and never pass through RGB.
        return resize_signal(clean,size,pipe.den.ae,'physical_bilinear')
    if mode=='signal_lift':
        return resize_signal(clean,size,pipe.den.ae,pipe.cfg.base_cfg.signal_lift)
    if mode!='packed_nearest':
        raise ValueError('Unknown fallback interpolation')
    if clean.ndim!=3 or type(size) is not int or size<1 or size%clean.shape[-1]:
        raise ValueError('Packed nearest fallback requires integer spatial enlargement')
    factor = size // clean.shape[-1]
    return clean.float().repeat_interleave(factor, -2).repeat_interleave(factor, -1)


@torch.no_grad()
def repair_candidate(candidate,fallback,accepted,feather_tokens,*,boundary_mode='feather'):
    if candidate.shape!=fallback.shape or accepted.ndim!=2:
        raise ValueError('Aligned candidate/fallback and a 2D admission grid are required')
    if boundary_mode not in ('feather','hard_margin'):
        raise ValueError('Unknown repair boundary mode')
    if type(feather_tokens) is not int or feather_tokens<0:
        raise ValueError('Repair boundary width must be a nonnegative integer')
    mask=F.interpolate(accepted.float()[None,None],size=candidate.shape[-2:],mode='nearest')[0,0]
    weight=mask
    if feather_tokens:
        radius=feather_tokens
        if boundary_mode=='hard_margin':
            # Same spatial footprint as the original feather: any token whose
            # neighborhood touches a rejection receives the complete parent.
            # No candidate/parent mixture survives in this transition band.
            bad=F.max_pool2d((1-mask)[None,None],2*radius+1,1,radius)[0,0]>0
            weight=(~bad).float()
        else:
            smooth=F.avg_pool2d(F.pad(mask[None,None],(radius,)*4,mode='replicate'),2*radius+1,stride=1)[0,0]
            weight=mask*smooth
    # Exact fallback for rejected tokens; no fine high-frequency residual survives.
    result=weight[None]*candidate.float()+(1-weight[None])*fallback.float()
    return result.detach(),weight


@torch.no_grad()
def reject_against_coarse(pipe,cleans,step,*,retry_predictor=None):
    cfg=pipe.cfg;settings=cfg.coarse_rejection;b=cfg.base_cfg;last=max(cleans)
    min_cosine,centered_min_cosine=thresholds_for_step(settings,step)
    if set(cleans)!=set(range(last+1)):
        raise ValueError('Coarse rejection requires contiguous proposal levels from zero')
    if last==0:
        return dict(cleans)
    reference=cleans[last].detach()
    side=reference.shape[-1]
    if side%settings.cell_pool:
        raise ValueError('Rejection cell_pool must divide the actual coarse proposal side')
    probe=pipe.features.local;view=[View(last,0,0,0)]
    gate_cfg=copy(cfg)
    gate_cfg.local=replace(cfg.local,structure_gate=replace(cfg.local.structure_gate,
        min_cosine=min_cosine,centered_min_cosine=centered_min_cosine))
    from .proposal_retry import retry_enabled_for_step
    retry_active=retry_enabled_for_step(settings,step)
    if retry_active and retry_predictor is None:
        raise RuntimeError('Enabled proposal retry requires a prediction callback')
    result=dict(cleans);records=[];extra_predictions=0
    with probe_grid(probe,side//settings.cell_pool):
        ref_features=probe.for_views(reference[None],last,view)[0].detach()
        # In hierarchical mode, first admit the next-coarser proposal against
        # the SAME coarse reference. A fine rejection can then reuse that
        # admitted proposal instead of jumping directly from native to 4K/8K.
        # Raw fine features and the gate itself are unchanged. Rejected content
        # in the intermediate proposal has already been replaced recursively.
        levels = range(last-1, -1, -1) if settings.fallback_source=='nearest_admitted' else range(last)
        for level in levels:
            size=cfg.output_size//2**level if getattr(settings,'min_cosine_offset_by_size',{}) else None
            min_cosine,centered_min_cosine=thresholds_for_step(settings,step,size=size)
            gate_cfg.local=replace(cfg.local,structure_gate=replace(cfg.local.structure_gate,
                min_cosine=min_cosine,centered_min_cosine=centered_min_cosine))
            boundary_mode=boundary_mode_for_level(settings,step,level)
            def measure(clean):
                low=pipe.ops.down_state(clean,last-level)
                features=probe.for_views(low[None],last,view)[0].detach()
                diagnostic={} if settings.save_diagnostics else None
                if diagnostic is None:
                    accepted,stats=feature_admission(features,ref_features,gate_cfg)
                else:
                    accepted,stats=feature_admission(features,ref_features,gate_cfg,diagnostics=diagnostic)
                return accepted,stats,diagnostic
            selected=cleans[level]
            accepted,stats,diagnostic=measure(selected)
            initial_accepted=accepted.clone()
            initial_stats=dict(stats)
            initial_rejected=float((~accepted).float().mean())
            attempts=[];selected_attempt=0
            if retry_active:
                for attempt in range(1,settings.retry_max_attempts+1):
                    if bool(accepted.all()):break
                    candidate,metadata=retry_predictor(level,attempt)
                    extra_predictions+=1
                    if candidate.shape!=selected.shape or not torch.isfinite(candidate).all():
                        raise RuntimeError('Retry returned invalid clean proposal')
                    candidate=candidate.detach().float()
                    new_accepted,new_stats,new_diagnostic=measure(candidate)
                    better=bool((~new_accepted).sum() < (~accepted).sum())
                    rescued=(~initial_accepted)&new_accepted
                    attempts.append(dict(attempt=attempt,selected=better,
                        rejected_cell_fraction=float((~new_accepted).float().mean()),
                        rescued_cell_fraction=float(rescued.float().mean()),
                        newly_rejected_cell_fraction=float((initial_accepted&~new_accepted).float().mean()),
                        prediction=metadata,**new_stats))
                    # Select one complete predicted image. Never construct a
                    # per-cell union of different old/new structural modes.
                    if better:
                        selected,accepted,stats,diagnostic=candidate,new_accepted,new_stats,new_diagnostic
                        selected_attempt=attempt
                if not bool(accepted.all()) and settings.retry_failure=='error':
                    failure=dict(step=step,level=level,initial_rejected_cell_fraction=initial_rejected,
                        rejected_cell_fraction=float((~accepted).float().mean()),
                        selected_attempt=selected_attempt,retry_attempts=attempts,
                        failure_policy='error',coarse_fallback_applied=False)
                    pipe.log.setdefault('coarse_retry_failures',[]).append(failure)
                    raise RuntimeError(f'Strict proposal retry failed at step {step}, level {level}: '
                                       f'{failure["rejected_cell_fraction"]:.3%} cells remain rejected')
            fallback_level = level+1 if settings.fallback_source=='nearest_admitted' else last
            fallback=resize_fallback(pipe,result[fallback_level],cleans[level].shape[-1])
            native_stats=None
            from .native_verification import native_enabled_for_step
            if level in settings.native_levels and native_enabled_for_step(settings,step):
                from .native_verification import verify_native
                native_reference=(fallback if fallback_level==last else
                    resize_fallback(pipe,reference,selected.shape[-1]))
                # The native windows belong to this scale. Use its fixed probe
                # noise and coordinates, not the finest scale's noise field.
                native_kwargs={} if level==0 else dict(level=level)
                accepted,native_stats,native_diagnostic=verify_native(pipe,selected,native_reference,accepted,**native_kwargs)
                if settings.save_diagnostics:
                    folder=Path(cfg.logging.out_dir)/(getattr(pipe,'artifact_prefix','sample')+'_reject_diagnostics')
                    folder.mkdir(parents=True,exist_ok=True)
                    native_path=folder/f'{step:02d}_level{level}_native.pt'
                    torch.save({k:(v.detach().cpu() if isinstance(v,torch.Tensor) else v)
                                for k,v in native_diagnostic.items()},native_path)
                    native_stats['diagnostic_path']=str(native_path)
                pipe.log.setdefault('native_verification',[]).append(dict(step=step,level=level,**native_stats))
            # Keep the old call/signature on the default branch for existing
            # diagnostic wrappers as well as exact legacy numerical behavior.
            boundary_options={} if boundary_mode=='feather' else dict(boundary_mode=boundary_mode)
            result[level],weight=repair_candidate(selected,fallback,accepted,settings.feather_tokens,**boundary_options)
            boundary_stats=dict(boundary_mode=boundary_mode,
                full_fallback_token_fraction=float((weight==0).float().mean()),
                mixed_token_fraction=float(((weight>0)&(weight<1)).float().mean()),
                retained_token_fraction=float((weight==1).float().mean()))
            if diagnostic is not None:
                folder=Path(cfg.logging.out_dir)/(getattr(pipe,'artifact_prefix','sample')+'_reject_diagnostics')
                folder.mkdir(parents=True,exist_ok=True)
                path=folder/f'{step:02d}_level{level}.pt'
                payload={key:(value.detach().cpu() if isinstance(value,torch.Tensor) else value)
                         for key,value in diagnostic.items()}
                payload.update(version=1,step=step,level=level,reference_level=last,
                    reference_packed_side=side,proposal_packed_side=cleans[level].shape[-1],
                    feature_grid=side//settings.cell_pool,min_cosine=min_cosine,
                    centered_min_cosine=centered_min_cosine,
                    feather_tokens=settings.feather_tokens,fallback_level=fallback_level,**boundary_stats,
                    fallback_interpolation=settings.fallback_interpolation,
                    fine_weight=weight.detach().cpu(),
                    source=('pre_coordination_retried_candidate_against_current_coarse_prediction'
                            if selected_attempt else 'pre_coordination_raw_candidate_against_current_coarse_prediction'))
                if retry_active:
                    payload.update(selected_attempt=selected_attempt,initial_accepted=initial_accepted.detach().cpu())
                if native_stats is not None:
                    payload.update(combined_accepted=accepted.detach().cpu(),native_verification=native_stats)
                torch.save(payload,path)
                stats['diagnostic_path']=str(path)
            retry_record=({} if not retry_active else dict(
                initial_rejected_cell_fraction=initial_rejected,initial_feature_stats=initial_stats,
                selected_attempt=selected_attempt,retry_attempts=attempts,
                retry_failure_policy=settings.retry_failure,
                remaining_coarse_fallback_fraction=float((~accepted).float().mean()),
                rescued_cell_fraction=float(((~initial_accepted)&accepted).float().mean()),
                newly_rejected_cell_fraction=float((initial_accepted&~accepted).float().mean())))
            records.append(dict(level=level,reference_level=last,reference_source='current_independent_coarse_prediction',
                reference_packed_side=side,feature_grid=side//settings.cell_pool,
                rejected_cell_fraction=float((~accepted).float().mean()),fine_weight_mean=float(weight.mean()),
                min_cosine=min_cosine,centered_min_cosine=centered_min_cosine,
                fallback='lifted_coarse_candidate',fallback_level=fallback_level,
                fallback_source=settings.fallback_source,
                fallback_interpolation=settings.fallback_interpolation,
                **boundary_stats,
                **({'native_verification':native_stats} if native_stats is not None else {}),**stats,**retry_record))
    records.sort(key=lambda row: row['level'])
    pipe.log.setdefault('coarse_rejection',[]).append(dict(step=step,levels=records,extra_velocity_predictions=extra_predictions))
    pipe._report('  coarse proposal rejection: '+str({r['level']:round(r['rejected_cell_fraction'],3) for r in records}))
    return result
