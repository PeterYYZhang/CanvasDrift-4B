"""Opt-in coarse-to-fine proposals with persistent noisy trajectories.

Only proposal conditioning changes: the shared canvas is still updated once by
the existing cross-scale coordinator from z_t. No additional velocity prediction,
clean initialization, fresh noise, feature backward or RGB conversion is used.
"""
from copy import copy
from dataclasses import replace
import torch
import torch.nn.functional as F

from canvasdrift_common.latent_ops import corrected_view
from canvasdrift_common.tiling import View
from canvasdriftv4.logging_utils import timed
from canvasdriftv4.structure_gate import feature_admission, probe_grid
from .coarse_rejection import repair_candidate, resize_fallback, thresholds_for_step, rejection_enabled_for_step
from .native_reference import fingerprint
from .scale_trajectories import scale_time


@torch.no_grad()
def condition_state(state, previous_clean, parent_clean, t, ops, strength):
    """Modify estimated low-frequency signal, preserving its noise residual.

    c' = c + strength U_delta(parent - D_state(c));
    z' = (1-t)c' + t e = z + (1-t)(c'-c).
    At t=1 the conditioning is necessarily zero. The first interval therefore
    uses parent information through rejection/repair only. Smooth physical
    operators are approximate projections; packed box has exact D U = I.
    """
    if state.shape!=previous_clean.shape or not 0<t<=1 or not 0<=strength<=1:
        raise ValueError('Invalid noisy conditioning input')
    coarse=ops.down_state(previous_clean.float(),1)
    if coarse.shape!=parent_clean.shape:
        raise ValueError('Parent must be exactly one scale coarser')
    if t==1 or strength==0:
        return state.detach().float(), previous_clean.detach().float()
    delta=strength*ops.up_delta(parent_clean.float()-coarse,1)
    clean=previous_clean.float()+delta
    return (state.float()+(1-t)*delta).detach(),clean.detach()


@torch.no_grad()
def admit_parent(pipe, candidate, parent, level, last, step):
    """Adjacent clean reference, compared on the same native probe grid.

    Reducing both to native size keeps feature memory bounded. In particular,
    4K is compared with the admitted 2K prediction, not the raw 1K prediction.
    """
    settings=pipe.cfg.coarse_rejection
    proposal_size=pipe.cfg.output_size//2**level
    ordinary,centered=thresholds_for_step(settings,step,size=proposal_size)
    cfg=copy(pipe.cfg)
    cfg.local=replace(cfg.local,structure_gate=replace(cfg.local.structure_gate,
        min_cosine=ordinary,centered_min_cosine=centered))
    fine_view=pipe.ops.down_state(candidate,last-level)
    parent_view=pipe.ops.down_state(parent,last-level-1)
    height,width=parent_view.shape[-2:]
    if height%settings.cell_pool or width%settings.cell_pool:
        raise ValueError('Rejection cells must divide both spatial dimensions')
    probe=pipe.features.local
    grid=height//settings.cell_pool if height==width else (height//settings.cell_pool,width//settings.cell_pool)
    with probe_grid(probe,grid):
        view=[View(last,0,0,0)]
        positive=probe.for_views(parent_view[None],last,view)[0].detach()
        query=probe.for_views(fine_view[None],last,view)[0].detach()
    accepted,stats=feature_admission(query,positive,cfg)
    from .coarse_rejection import boundary_mode_for_level
    mode=boundary_mode_for_level(settings,step,level)
    fallback=resize_fallback(pipe,parent,candidate.shape[-1])
    repaired,weight=repair_candidate(candidate,fallback,accepted,settings.feather_tokens,boundary_mode=mode)
    record=dict(level=level,proposal_size=proposal_size,reference_level=level+1,
        reference_source='current_admitted_parent_prediction',
        reference_sha256=fingerprint(parent),comparison_level=last,
        min_cosine=ordinary,centered_min_cosine=centered,
        rejected_cell_fraction=float((~accepted).float().mean()),
        fallback_level=level+1,fallback_source='nearest_admitted',
        fallback_interpolation=settings.fallback_interpolation,
        fine_weight_mean=float(weight.mean()),boundary_mode=mode,
        full_fallback_token_fraction=float((weight==0).float().mean()),
        mixed_token_fraction=float(((weight>0)&(weight<1)).float().mean()),
        **stats)
    return repaired,record


@torch.no_grad()
def predict_bottom_up(pipe,z,t,h,prompt,seed,*,full_attention=False,admission=None):
    # Import at call time so existing prediction wrappers still observe calls.
    from .multiscale import predict_clean_pair
    from canvasdriftv4_clear.rope import proposal_ntk
    cfg=pipe.cfg;b=cfg.base_cfg;last=cfg.proposal_level_count()-1
    next_t=pipe._multiscale_times[h+1];ratio=next_t/t
    ordinary,centered=thresholds_for_step(cfg.coarse_rejection,h)
    rejection=rejection_enabled_for_step(cfg.coarse_rejection,h)
    pipe.log.setdefault('coarse_rejection_stages',[]).append(dict(
        step=h,enabled=rejection,min_cosine=ordinary,centered_min_cosine=centered))
    pipe.log.setdefault('proposal_inputs',[]).append(dict(step=h,size=cfg.output_size,
        outer_t=t,proposal_t=t,amplitude_snr_gain=1.,source='bottom_up_persistent_noisy_states',
        additional_velocity_predictions=0,sampler_state_unchanged=True))
    accepted={};inputs={};records={};gates=[]
    native_clock = (cfg.multiscale_prediction.scale_clock == 'shared'
                    or getattr(pipe, 'native_scale_clock', False))
    for level in range(last,-1,-1):
        shared,s=corrected_view(z,level,t)
        if native_clock:
            # An introduced scale already has its own unit-variance noisy
            # trajectory. Resume that trajectory at the outer native time;
            # corrected_view's time belongs only to a newly pooled shared
            # view. The newest scale (level 0) is lifted at this same time.
            if level and tuple(shared.shape) not in pipe._scale_trajectories.states:
                raise RuntimeError('Native-clock continuation requires a seeded lower-resolution trajectory')
            s=t
        state,trajectory=pipe._scale_trajectories.input(shared,s)
        cached=pipe._scale_trajectories.states.get(tuple(state.shape))
        if cached is not None:
            previous_clean=cached[1]
            clean_source='previous_same_resolution_admitted_clean'
        elif t<1:
            # A newly lifted scale already contains carried signal. Condition
            # its residual against that estimate, not zero (which would add
            # the whole parent signal for a second time). The corrected model
            # input uses packed box pooling, so its clean estimate does too.
            carried=getattr(pipe,'_proposal_clean',None)
            if carried is None or carried.shape!=z.shape:
                raise RuntimeError('Progressive bottom-up needs the carried lift estimate for conditioning')
            previous_clean=F.avg_pool2d(carried.float(),2**level)
            clean_source='lifted_carried_estimate_conditioning_only'
        else:
            previous_clean=torch.zeros_like(state)
            clean_source='zero_at_pure_noise'
        before=fingerprint(state)
        conditioning=dict(step=h,level=level,base_input_sha256=before,
            conditioning_clean_source=clean_source,
            t=s,signal_coefficient=1-s,parent_level=None,
            noise_residual_preserved=True,new_noise_draws=0)
        if level<last:
            parent=accepted[level+1]
            state,_=condition_state(state,previous_clean,parent,s,pipe.ops,
                                    cfg.multiscale_prediction.bottom_up_strength)
            conditioning.update(parent_level=level+1,parent_sha256=fingerprint(parent),
                strength=cfg.multiscale_prediction.bottom_up_strength,
                active=s<1 and cfg.multiscale_prediction.bottom_up_strength>0)
        conditioning['conditioned_input_sha256']=fingerprint(state)
        pipe.log.setdefault('bottom_up_conditioning',[]).append(conditioning)
        inputs[level]=(state,s)
        radius=pipe._proposal_radius(max(state.shape[-2:]))
        scale_size=max(state.shape[-2:])*b.base_res//b.R
        scale_full=cfg.multiscale_prediction.full_attention_by_size.get(scale_size,full_attention)
        emb=(pipe._candidate_prompts or {}).get(level,prompt)
        calls=pipe.den.velocity_forward_calls;attn=pipe.clear_attention.calls
        with timed(pipe.log,'independent_scale_prediction',pipe.device,hr=h,level=level):
            if scale_full:raw=pipe._predict_full_clean(state,s,emb,h,level)
            else:raw=(predict_clean_pair(pipe,state,s,emb) if radius==cfg.clear.radii[0]
                      else predict_clean_pair(pipe,state,s,emb,radii=[radius]))
        if len(raw)!=1 or not torch.isfinite(raw).all():
            raise RuntimeError('Bottom-up needs one finite proposal per scale')
        clean=raw[0].float().detach()
        if level==last or not rejection:admitted=clean
        else:
            with timed(pipe.log,'coarse_rejection',pipe.device,hr=h,level=level):
                if admission is None:
                    admitted,gate=admit_parent(pipe,clean,accepted[level+1],level,last,h)
                else:
                    admitted,gate=admission(clean,accepted[level+1],state,s,level,last,h,emb,seed)
            gates.append(gate)
        accepted[level]=admitted
        record=dict(step=h,level=level,size=cfg.output_size,
            scale_size=max(state.shape[-2:])*b.base_res//b.R,packed_side=max(state.shape[-2:]),
            packed_shape=list(state.shape[-2:]),
            outer_t=t,model_t=s,target_t=next_t,
            attention_mode='full' if scale_full else 'local',
            radii=[] if scale_full else [radius],radius_units='packed_tokens',
            radius_xy=None if scale_full else cfg.clear.radius_xy,
            down_factor=cfg.clear.down_factor,predictions=1,
            ntk_factor=proposal_ntk(cfg.clear,*state.shape[-2:]),
            ntk_mode=cfg.clear.ntk_mode,
            scale_clock='native_absolute' if native_clock else 'pooled_corrected',
            model_forward_calls=pipe.den.velocity_forward_calls-calls,
            attention_calls=pipe.clear_attention.calls-attn,
            source='bottom_up_persistent_noisy_state',trajectory=trajectory,
            input_sha256=fingerprint(state),clean_sha256=fingerprint(clean),
            admitted_clean_sha256=fingerprint(admitted),new_noise_draws=0,
            position_ids='current_scale_grid',candidate_space='next_state')
        if cfg.multiscale_prediction.save_predictions:
            from pathlib import Path
            folder=Path(cfg.logging.out_dir)/(getattr(pipe,'artifact_prefix','multiscale')+'_scale_predictions')
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/f'{h:02d}_level{level}_proposals.pt'
            torch.save(dict(raw_clean=clean.cpu(),admitted_clean=admitted.cpu(),
                            step=h,level=level,model_t=float(s)),path)
            record['latent_path']=str(path)
        records[level]=record;pipe.log.setdefault('clear_proposals',[]).append(record)
        pipe.log['hr_view_predictions']+=1
        pipe.log['hr_context_predictions']=pipe.log.get('hr_context_predictions',0)+1
        pipe.log['view_counts'][h,level]=0;pipe.log['model_times'][h,level]=s
        pipe._report(f'  bottom-up scale {level}: {record["scale_size"]}px, t={s:.6f}; '+
            ('native trajectory' if level==last else
             (f'condition + reject against admitted level {level+1}' if rejection else
              f'condition against level {level+1}; reject disabled')))
    pipe.log.setdefault('coarse_rejection',[]).append(dict(step=h,enabled=rejection,
        levels=sorted(gates,key=lambda row:row['level']),
        extra_velocity_predictions=sum(g.get('extra_velocity_predictions',0) for g in gates)))
    targets={}
    for level in range(last+1):
        state,s=inputs[level];clean=accepted[level]
        # Target is expressed against the shared canvas, as in the original
        # coordinator. The private trajectory advances its conditioned input.
        target=ratio*pipe.ops.down_state(z,level)+(1-ratio)*clean
        targets[level]=target.detach();records[level]['target_sha256']=fingerprint(target)
        next_s=next_t if native_clock else scale_time(next_t,level)
        endpoint=pipe._scale_trajectories.advance(state,clean,s,next_s)
        pipe.log.setdefault('scale_trajectory_updates',[]).append(dict(
            step=h,level=level,t=s,t_next=next_s,input_sha256=fingerprint(state),
            admitted_sha256=fingerprint(clean),next_state_sha256=fingerprint(endpoint),
            source='bottom_up_admitted_prediction',rejection_enabled=rejection,new_noise_draws=0))
    return {l:[] for l in targets},targets,{}
