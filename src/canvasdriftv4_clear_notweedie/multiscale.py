"""Independent single-radius prediction on each noisy scale, then shared-state drift.

Model inputs use the original packed box pooling and its analytic time/amplitude
correction. Drift retains V4's physical smooth state/displacement operators.
As in the original V4, identifying pooled packed signal with a coarser VAE
latent is a modeling approximation, not an exact VAE scale-equivariance claim.

Each independently predicted clean q_l is mapped to the common outer target
time: T_l = r * smooth_down(z_t,l) + (1-r) * q_l. The optimized next-state
canvas starts at z_t, and is consumed directly by the sampler (no second Euler).
The opt-in clean_proxy kernel instead matches q_l directly, still starts its
optimization at z_t, and maps the optimized clean to the target time exactly once.
"""
import math
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import torch

from canvasdrift_common.canvas import crop_views
from canvasdrift_common.latent_ops import corrected_view,consensus_step
from canvasdrift_common.seeds import derive_gen
from canvasdrift_common.tiling import View,make_views
from canvasdriftv4.logging_utils import timed
from canvasdriftv4.progressive import progressive_schedule
from canvasdriftv4_clear.proposals import predict_clean_pair,predict_velocity_pair
from canvasdriftv4_clear.rope import proposal_ntk
from .native_reference import effective_clean,fingerprint
from .pipeline import ClearNoTweedie,proposal_state


@torch.no_grad()
def retime_lifted_state(state,clean,source_t,target_t):
    """Recompose the lifted clean/residual pair at another flow time, without RNG.

    This is a time reparameterization using an estimated residual, not an
    additional forward diffusion transition with independent fresh noise.
    """
    if state.shape!=clean.shape or not 0<source_t<=1 or not 0<target_t<=1:
        raise ValueError('Retiming needs matching states and positive flow times up to one')
    if source_t==target_t:return state
    residual=(state.float()-(1-source_t)*clean.float())/source_t
    return ((1-target_t)*clean.float()+target_t*residual).detach()


class MultiscaleClearPipeline(ClearNoTweedie):
    def __init__(self,cfg,device='cuda',**kwargs):
        if not cfg.multiscale_prediction.enabled:
            raise ValueError('Independent multiscale prediction must be explicitly enabled')
        super().__init__(cfg,device,**kwargs)
        self._multiscale_times=None
        self._multiscale_next=None
        from .scale_trajectories import ScaleTrajectories
        self._scale_trajectories=ScaleTrajectories()
        self._temporal_coarse_clean=None

    def _proposal_radius(self,side):
        size=side*self.cfg.base_cfg.base_res//self.cfg.base_cfg.R
        return self.cfg.multiscale_prediction.radius_by_size.get(size,self.cfg.clear.radii[0])

    @torch.no_grad()
    def _full_velocity(self,state,t,prompt):
        """One unmasked forward with scoped NTK and Flash SDPA."""
        from canvasdriftv4.progressive import FullViewAttention
        from canvasdriftv4_clear.rope import scaled_rope,chunked_rope,proposal_ntk,rope_options
        backend=FullViewAttention() if self.device.type=='cuda' else nullcontext()
        with scaled_rope(self.den.model,proposal_ntk(self.cfg.clear,*state.shape[-2:]),**rope_options(self.cfg.clear,*state.shape[-2:],self.cfg.base_cfg.R)), chunked_rope(self.cfg.clear.rope_chunk_tokens), backend:
            velocity=self.den.predict_velocity(state[None],t,prompt)
        if not torch.isfinite(velocity).all():raise RuntimeError('Non-finite full-attention velocity')
        return velocity,getattr(backend,'flash_calls',0)

    @torch.no_grad()
    def _predict_full_clean(self,state,t,prompt,step,level):
        """One unmasked candidate forward, replacing the local forward at this scale."""
        from canvasdriftv4_clear.rope import proposal_ntk
        velocity,flash_calls=self._full_velocity(state,t,prompt)
        clean=(state[None].float()-t*velocity.float()).detach()
        if not torch.isfinite(clean).all():raise RuntimeError('Non-finite full-attention candidate')
        self.log.setdefault('full_attention_proposals',[]).append(dict(
            step=step,level=level,packed_side=state.shape[-1],model_t=float(t),
            ntk_factor=proposal_ntk(self.cfg.clear,*state.shape[-2:]),source='current_noisy_scale',
            flash_calls=flash_calls,local_attention=False,
            additional_velocity_predictions=0))
        return clean

    @torch.no_grad()
    def _initial_full_velocity(self,z,t,prompt):
        from canvasdriftv4_clear.rope import proposal_ntk
        if z.ndim!=4 or len(z)!=1:raise ValueError('Initial full attention requires one canvas')
        calls=self.den.velocity_forward_calls
        velocity,flash_calls=self._full_velocity(z[0],t,prompt)
        self.log.setdefault('initial_full_predictions',[]).append(dict(
            size=max(z.shape[-2:])*self.cfg.base_cfg.base_res//self.cfg.base_cfg.R,
            packed_side=max(z.shape[-2:]),packed_shape=list(z.shape[-2:]),t=float(t),ntk_factor=proposal_ntk(self.cfg.clear,*z.shape[-2:]),
            model_forward_calls=self.den.velocity_forward_calls-calls,
            flash_calls=flash_calls,source='initial_noisy_state',reference_prediction=False))
        return velocity

    @torch.no_grad()
    def _initial_local_velocity(self,z,t,prompt):
        """One actual LR-prefix prediction on an enlarged grid, no reference branch."""
        if z.ndim!=4 or len(z)!=1:
            raise ValueError('The local-attention LR prefix requires one canvas')
        radius=self._proposal_radius(z.shape[-1])
        calls=self.den.velocity_forward_calls
        result=predict_velocity_pair(self,z[0],t,prompt,radii=[radius])
        self.log.setdefault('initial_local_predictions',[]).append(dict(
            size=z.shape[-1]*self.cfg.base_cfg.base_res//self.cfg.base_cfg.R,
            packed_side=z.shape[-1],t=float(t),radii=[radius],
            model_forward_calls=self.den.velocity_forward_calls-calls,
            source='initial_noisy_state',reference_prediction=False))
        return result

    def _handoff_and_reference(self,den,cfg,prompt,seed,**kwargs):
        if self.cfg.multiscale_prediction.persistent_seed=='lr_prefix':
            def capture_lr(state,clean,t):
                self._scale_trajectories.seed_lr(state,clean,t)
                record=dict(packed_side=state.shape[-1],t=float(t),
                    state_sha256=fingerprint(state),clean_sha256=fingerprint(clean),
                    source='actual_lr_noisy_endpoint_before_lifting',
                    additional_velocity_predictions=0,new_noise_draws=0)
                if self.cfg.multiscale_prediction.save_predictions:
                    folder=Path(self.cfg.logging.out_dir)/(getattr(self,'artifact_prefix','multiscale')+'_scale_predictions')
                    folder.mkdir(parents=True,exist_ok=True)
                    path=folder/'lr_trajectory_seed.pt'
                    torch.save(dict(state=state.cpu(),clean=clean.cpu(),t=float(t)),path)
                    record['path']=str(path)
                self.log['lr_trajectory_seed']=record
            kwargs['lr_state_observer']=capture_lr
        schedule_size=self.cfg.multiscale_prediction.schedule_size or cfg.base_cfg.base_res
        schedule_tokens=(schedule_size*cfg.base_cfg.R//cfg.base_cfg.base_res)**2
        if self.cfg.multiscale_prediction.schedule_size is not None:
            kwargs['schedule_image_seq_len']=schedule_tokens
        lr_size=self.cfg.multiscale_prediction.lr_schedule_size
        if lr_size is not None:
            kwargs['schedule_image_seq_len']=(lr_size*cfg.base_cfg.R//cfg.base_cfg.base_res)**2
        self.log['sampling_schedule']=dict(size=schedule_size,image_seq_len=schedule_tokens,
            steps=cfg.reference.lr_full_steps,source='flux2.get_schedule',
            explicit_size=self.cfg.multiscale_prediction.schedule_size is not None)
        if self.cfg.multiscale_prediction.direct_start:
            from flux2.sampling import get_schedule
            from canvasdriftv4.reference import noise
            schedule=getattr(den,'native_schedule',get_schedule)
            native=list(schedule(cfg.reference.lr_full_steps,schedule_tokens))
            native[0],native[-1]=1.,0.
            z=kwargs.get('handoff_noise')
            if z is None:z=noise(den,seed,'handoff_noise',cfg.base_cfg.side)
            z=z.detach().clone().float()
            # The shared runner carries a canvas slot; it contains noise here,
            # not a clean estimate. Every drift iteration initializes from z_t.
            result=(z,z.clone(),None,native,z.clone())
            self.log['direct_noise_start']=dict(size=cfg.output_size,packed_side=z.shape[-1],
                t=1.,seed_tag='handoff_noise',sha256=fingerprint(z),lr_predictions=0,
                initial_canvas='current_noisy_state',lifting_calls=0)
        elif self.cfg.clear.initial_size not in (None,self.cfg.base_cfg.base_res):
            from canvasdriftv4.reference import handoff_and_reference
            size=self.cfg.clear.initial_size
            kwargs['initial_side']=size//16
            full=self.cfg.multiscale_prediction.initial_full_attention
            kwargs['velocity_predictor']=self._initial_full_velocity if full else self._initial_local_velocity
            if self.cfg.proposal_input.lift_space=='rgb':
                kwargs['signal_resizer']=self._resize_lift_signal
            self.log['initial_resolution']=size
            self._report(f'Initial prefix at {size}px with {"full" if full else "local"} attention; {cfg.reference.lr_full_steps}-step schedule shifted for {schedule_size}px ({schedule_tokens} tokens)')
            result=handoff_and_reference(den,cfg,prompt,seed,**kwargs)
        else:
            result=super()._handoff_and_reference(den,cfg,prompt,seed,**kwargs)
        pg=self.cfg.progressive
        sizes=pg.stage_sizes or [pg.mid_size]*pg.mid_steps+[self.cfg.output_size]*self.cfg.hr_steps
        if lr_size is not None:
            from flux2.sampling import get_schedule
            schedule=getattr(den,'native_schedule',get_schedule)
            outer=list(schedule(cfg.reference.lr_full_steps,schedule_tokens))
            outer[0],outer[-1]=1.,0.
            lr_times=result[3]
            source_t=lr_times[cfg.lr_steps]
            retime=self.cfg.multiscale_prediction.retime_after_lift
            self.log['post_lr_native_schedule']=list(outer)
            if retime:
                target_t=progressive_schedule(outer,self.cfg,len(sizes))[0]
                state=retime_lifted_state(result[0],result[1],source_t,target_t)
            else:
                # Keep the lifted state bitwise untouched. Its model time is
                # the actual LR endpoint, not the higher-time outer knot.
                outer[:cfg.lr_steps+1]=lr_times[:cfg.lr_steps+1]
                if any(a<=b for a,b in zip(outer,outer[1:])):
                    raise ValueError('Without retiming the LR endpoint must exceed the next outer knot')
                state=result[0]
                target_t=source_t
                self.log['sampling_schedule']['mixed_lr_prefix']=True
            self.log['lr_native_schedule']=lr_times
            self.log['lr_sampling_schedule']=dict(size=lr_size,
                image_seq_len=kwargs['schedule_image_seq_len'],source='flux2.get_schedule',
                steps=cfg.reference.lr_full_steps,executed_steps=cfg.lr_steps)
            self.log['handoff_retime']=dict(source_t=source_t,target_t=target_t,
                enabled=retime,
                source_size=self.cfg.clear.initial_size or cfg.base_cfg.base_res,
                lifted_size=cfg.output_size,noise_source='existing_lifted_estimated_residual',
                additional_velocity_predictions=0,additional_noise_draws=0,
                state_before_sha256=fingerprint(result[0]),state_after_sha256=fingerprint(state))
            result=(state,result[1],result[2],outer,*result[4:])
            action=f're-noise to {schedule_size}px t={target_t:.6f}' if retime else 'preserve time/noise ratio; later outer knots unchanged'
            self._report(f'LR shift {lr_size}px: handoff t={source_t:.6f}; lift and {action}')
        self._multiscale_times=progressive_schedule(result[3],self.cfg,len(sizes))
        self.log['multiscale_handoff_sha256']=[fingerprint(x) for x in result[:2]]
        if self.cfg.multiscale_prediction.temporal_coarse_rejection:
            if len(result)!=5:raise RuntimeError('Missing LR clean for temporal coarse check')
            self._temporal_coarse_clean=result[4].detach().clone()
        return result

    def _record_stage(self,name,value,**kwargs):
        if name=='00_lr1_clean' and 'lr_native_schedule' in self.log:
            kwargs['t']=self.log['lr_native_schedule'][self.cfg.lr_steps]
        return super()._record_stage(name,value,**kwargs)

    def _views(self,h,level,seed):
        b=self.cfg.base_cfg
        if level==b.L:return [View(level,0,0,0)]
        gen=derive_gen(seed,'v2','shift',h,level,device=self.device)
        if b.zoom==2 and self.cfg.output_size==self.cfg.progressive.mid_size and self.cfg.progressive.mid_window_layout=='fixed_grid':
            gen=None
        return make_views(level,b.zoom,b.R,b.latent_cell,gen)

    @torch.no_grad()
    def _retry_coarse_proposal(self,z,t,h,level,reference,attempt,prompt):
        from torch.nn import functional as F
        from .proposal_retry import retry_input
        from .coarse_rejection import resize_fallback
        if self._proposal_clean is None:
            raise RuntimeError('Proposal retry requires the original carried clean estimate')
        state,model_t=corrected_view(z,level,t)
        # Match corrected_view's packed-box state decomposition exactly.
        previous=self._proposal_clean.float()
        if level:previous=F.avg_pool2d(previous,2**level)
        parent=resize_fallback(self,reference,state.shape[-1])
        gain=self.cfg.proposal_input.snr_gain[h]*self.cfg.coarse_rejection.retry_gain_multiplier**attempt
        retry_z,retry_t=retry_input(state,previous,parent,model_t,gain)
        radius=self._proposal_radius(state.shape[-1])
        level_prompt=(self._candidate_prompts or {}).get(level,prompt)
        calls=self.den.velocity_forward_calls
        with timed(self.log,'coarse_proposal_retry',self.device,hr=h,level=level,attempt=attempt):
            raw=predict_clean_pair(self,retry_z,retry_t,level_prompt,radii=[radius])
        if len(raw)!=1 or not torch.isfinite(raw).all():
            raise RuntimeError('Invalid retried clean proposal')
        clean=raw[0].float().detach()
        self.log['hr_view_predictions']+=1
        self.log['hr_context_predictions']=self.log.get('hr_context_predictions',0)+1
        record=dict(step=h,level=level,attempt=attempt,size=self.cfg.output_size,
            scale_size=state.shape[-1]*self.cfg.base_cfg.base_res//self.cfg.base_cfg.R,
            outer_t=float(t),original_model_t=model_t,model_t=retry_t,
            amplitude_snr_gain=gain,target_t=float(self._multiscale_times[h+1]),
            model_forward_calls=self.den.velocity_forward_calls-calls,radius=radius,
            parent_source='current_independent_coarsest_prediction',
            residual_source='original_state_and_carried_clean',
            new_noise_draws=0,sampler_state_unchanged=True,
            input_sha256=fingerprint(retry_z),clean_sha256=fingerprint(clean))
        self.log.setdefault('coarse_retry_predictions',[]).append(record)
        self._report(f'  retry scale {level}, attempt {attempt}: gain={gain:g}, model t={retry_t:.6f}')
        return clean,record

    @torch.no_grad()
    def _repair_proposal(self,proposal_z,proposal_t,h,level,original,context,mask,attempt,prompt):
        from canvasdrift_common.latent_ops import resample_weights
        from .masked_repair import conditional_repair
        state,model_t=corrected_view(proposal_z,level,proposal_t)
        # Keep the original input and sampling knots; only this conditional
        # proposal trajectory adds evaluations. Outer z/t are never changed.
        native=self.log['native_schedule']
        tail=[model_t]+[float(u) for u in native if 0<=u<model_t]
        times=resample_weights(tail,self.cfg.coarse_rejection.repair_steps+1)
        radius=self._proposal_radius(state.shape[-1])
        level_prompt=(self._candidate_prompts or {}).get(level,prompt)
        before=self.den.velocity_forward_calls
        cached=0
        def predict(x,u):
            nonlocal cached
            if cached==0 and u==model_t and torch.equal(x,state):
                cached+=1
                return original
            q=predict_clean_pair(self,x,u,level_prompt,radii=[radius])
            self.log['hr_view_predictions']+=1
            self.log['hr_context_predictions']=self.log.get('hr_context_predictions',0)+1
            return q[0]
        with timed(self.log,'masked_conditional_repair',self.device,hr=h,level=level,attempt=attempt):
            clean,record=conditional_repair(state,context,model_t,mask,times,predict)
        evaluations=record['velocity_predictions']
        record.update(step=h,level=level,attempt=attempt,
            integration_steps=evaluations,velocity_predictions=self.den.velocity_forward_calls-before,
            cached_initial_prediction=cached,model_t=model_t,radius=radius,
            outer_sampler_unchanged=True,new_noise_draws=0,
            input_source='original_proposal_noisy_state',
            context_source='same_resolution_accepted_proposal_exterior',
            coarse_latent_injection=False,input_sha256=fingerprint(state),
            clean_sha256=fingerprint(clean),times_source='remaining_native_knots_resampled_by_index')
        self.log.setdefault('masked_repair_predictions',[]).append(record)
        return clean,record

    @torch.no_grad()
    def _candidates(self,z,t,h,prompt,seed):
        factors=self.cfg.multiscale_prediction.down_factor_by_step
        if factors is None:
            return self._candidates_with_attention(z,t,h,prompt,seed)
        if not 0<=h<len(factors):
            raise ValueError('Missing down_factor_by_step entry for current interval')
        # The attention interceptor owns a separate config after bind_stage.
        # Scope both readers; neither the LR path nor later probes/runs inherit
        # this override, including when candidate prediction raises.
        original=self.cfg.clear;attention_original=self.clear_attention.cfg
        self.cfg.clear=replace(original,down_factor=factors[h])
        self.clear_attention.cfg=replace(attention_original,down_factor=factors[h])
        try:
            return self._candidates_with_attention(z,t,h,prompt,seed)
        finally:
            self.cfg.clear=original
            self.clear_attention.cfg=attention_original

    @torch.no_grad()
    def _candidates_with_attention(self,z,t,h,prompt,seed):
        full_schedule=self.cfg.multiscale_prediction.full_attention_by_step
        if full_schedule is not None and not 0<=h<len(full_schedule):
            raise ValueError('Missing full_attention_by_step entry for current interval')
        full_attention=full_schedule is not None and full_schedule[h]
        if self.cfg.multiscale_prediction.drift_space=='packed_box':
            # bind_stage installs the physical operators at each outer step.
            # This opt-in control matches drift to corrected_view's pooling.
            from .scale_ops import PackedBoxOperators
            self.ops=PackedBoxOperators()
        if self.cfg.multiscale_prediction.bottom_up:
            from .bottom_up import predict_bottom_up
            return predict_bottom_up(self,z,t,h,prompt,seed,full_attention=full_attention,
                                     admission=getattr(self,'_admit_scale',None))
        b=self.cfg.base_cfg;next_t=self._multiscale_times[h+1];ratio=next_t/t
        # An optional stronger proposal input shares the carried clean estimate
        # and its estimated noise residual across ALL prediction scales. This
        # only changes the proposal heuristic, not the actual sampler state,
        # target time, drift initialization, or the number of model calls.
        gain=self.cfg.proposal_input.snr_gain[h]
        proposal_z,proposal_t=z,t
        if gain!=1:
            if self._proposal_clean is None:
                raise RuntimeError('Stronger multiscale proposals need a carried clean estimate')
            proposal_z,proposal_t=proposal_state(z,self._proposal_clean,t,gain)
        self.log.setdefault('proposal_inputs',[]).append(dict(
            step=h,size=self.cfg.output_size,outer_t=float(t),proposal_t=float(proposal_t),
            amplitude_snr_gain=gain,source='current_noisy_state' if gain==1 else 'carried_clean',
            additional_velocity_predictions=0,sampler_state_unchanged=True))
        views={};candidates={};features={};finest=None
        from .coarse_rejection import rejection_enabled_for_step,thresholds_for_step
        rejection=rejection_enabled_for_step(self.cfg.coarse_rejection,h)
        ordinary,centered=thresholds_for_step(self.cfg.coarse_rejection,h)
        self.log.setdefault('coarse_rejection_stages',[]).append(dict(
            step=h,enabled=rejection,min_cosine=ordinary,centered_min_cosine=centered))
        if self.cfg.coarse_rejection.enabled and not rejection:
            self._report(f'  coarse proposal rejection OFF at step {h}; skipping rejection probes')
        coordinate=self.cfg.multiscale_prediction.update_mode=='cross_scale'
        raw_cleans={};records={};scale_inputs={}
        persistent=self.cfg.multiscale_prediction.state_source=='persistent'
        persistent_levels=self.cfg.multiscale_prediction.persistent_levels_by_step
        if persistent_levels is not None and (h>=len(persistent_levels)
                or any(level>=self.cfg.proposal_level_count() for level in persistent_levels[h])):
            raise ValueError('Persistent input selection does not match the active stage')
        self._candidate_detail_cache={}
        for level in range(self.cfg.proposal_level_count()):
            state,s=corrected_view(proposal_z,level,proposal_t)
            trajectory_info=None
            if persistent:
                shared=state
                if persistent_levels is None or level in persistent_levels[h]:
                    state,trajectory_info=self._scale_trajectories.input(shared,s)
                else:
                    trajectory_info=dict(source='shared_by_policy',source_t=s,retimed=False)
                trajectory_info.update(shared_input_sha256=fingerprint(shared),
                    rms_vs_shared=float((state-shared).square().mean().sqrt()))
                # Save every admitted scale, including currently shared inputs:
                # a later stage may continue that resolution's own trajectory.
                scale_inputs[level]=(state,s)
            radius=self._proposal_radius(state.shape[-1])
            scale_size=max(state.shape[-2:])*b.base_res//b.R
            scale_full=self.cfg.multiscale_prediction.full_attention_by_size.get(scale_size,full_attention)
            level_prompt=(self._candidate_prompts or {}).get(level,prompt)
            calls=self.den.velocity_forward_calls;attention_calls=self.clear_attention.calls
            with timed(self.log,'independent_scale_prediction',self.device,hr=h,level=level):
                if scale_full:
                    raw=self._predict_full_clean(state,s,level_prompt,h,level)
                else:
                    raw=(predict_clean_pair(self,state,s,level_prompt) if radius==self.cfg.clear.radii[0]
                         else predict_clean_pair(self,state,s,level_prompt,radii=[radius]))
            if len(raw)!=1:raise RuntimeError('Each scale must predict exactly once')
            clean=raw[0].float()
            if level==0:finest=clean
            current=self.ops.down_state(z,level)
            target=(clean if self.cfg.multiscale_prediction.kernel_space=='clean_proxy'
                    else ratio*current+(1-ratio)*clean).detach()
            vlist=[] if coordinate else self._views(h,level,seed)
            crops=None if coordinate else crop_views(target,vlist,b.R).detach()
            views[level]=vlist;candidates[level]=target if coordinate else crops
            if rejection:raw_cleans[level]=clean
            elif not coordinate:features[level]=self.features.local.for_views(crops,level,vlist).detach()
            record=dict(step=h,level=level,size=self.cfg.output_size,
                scale_size=state.shape[-1]*b.base_res//b.R,packed_side=state.shape[-1],
                outer_t=float(t),proposal_t=float(proposal_t),amplitude_snr_gain=gain,
                model_t=s,target_t=float(next_t),radii=[] if scale_full else [radius],
                attention_mode='full' if scale_full else 'local',
                radius_units='packed_tokens',
                ntk_factor=proposal_ntk(self.cfg.clear,*state.shape[-2:]),
                radius_pixels=None if scale_full else radius*b.base_res//b.R,
                diameter_pixels=None if scale_full else 2*radius*b.base_res//b.R,
                down_factor=self.cfg.clear.down_factor,
                global_kv_tokens=((state.shape[-2]//self.cfg.clear.down_factor)*(state.shape[-1]//self.cfg.clear.down_factor)
                                  if not scale_full and self.cfg.clear.down_factor>1 else 0),
                predictions=1,model_forward_calls=self.den.velocity_forward_calls-calls,
                attention_calls=self.clear_attention.calls-attention_calls,
                source='current_noisy_scale' if gain==1 else 'carried_clean_snr_guided_scale',
                model_input_operator='packed_box_with_time_correction',
                drift_operator=('packed_box' if self.cfg.multiscale_prediction.drift_space=='packed_box'
                                else 'physical_'+self.cfg.scale_ops.mode),
                input_sha256=fingerprint(state),clean_sha256=fingerprint(clean),
                target_sha256=fingerprint(target),
                rms_vs_downsampled_finest=float((clean-self.ops.down_state(finest,level)).square().mean().sqrt()),
                position_ids='current_scale_grid',candidate_space=self.cfg.multiscale_prediction.kernel_space,new_noise_draws=0)
            if self.cfg.multiscale_prediction.save_predictions:
                folder=Path(self.cfg.logging.out_dir)/(getattr(self,'artifact_prefix','multiscale')+'_scale_predictions')
                folder.mkdir(parents=True,exist_ok=True)
                path=folder/f'{h:02d}_level{level}_clean.pt'
                torch.save(dict(clean=clean.detach().cpu(),outer_t=float(t),model_t=s,target_t=float(next_t),
                                step=h,level=level,clean_sha256=record['clean_sha256']),path)
                record['latent_path']=str(path)
            self.log.setdefault('clear_proposals',[]).append(record)
            records[level]=record
            if trajectory_info is not None:
                record['trajectory']=trajectory_info
                record['source']=trajectory_info['source']
                if trajectory_info['source']!='shared_by_policy':
                    record['model_input_operator']='persistent_scale_with_explicit_time_alignment'
            self.log['hr_view_predictions']+=1
            self.log['hr_context_predictions']=self.log.get('hr_context_predictions',0)+1
            self.log['view_counts'][h,level]=len(vlist);self.log['model_times'][h,level]=s
            self.log.setdefault('clear_crop_counts',[]).append(dict(step=h,level=level,
                source='independent_scale_prediction',unique_windows=len(vlist),candidate_crops=len(vlist),extra_velocity_predictions=0))
            attention_label='full attention' if scale_full else f'radius={radius} ({record["diameter_pixels"]}px diameter)'
            self._report(f'  independent scale {level}: {record["scale_size"]}px, {attention_label}, model t={s:.6f}, one prediction -> {len(vlist)} drift windows')
        if rejection:
            from .coarse_rejection import reject_against_coarse
            with timed(self.log,'coarse_rejection',self.device,hr=h):
                if self.cfg.multiscale_prediction.temporal_coarse_rejection:
                    from .temporal_rejection import temporal_admit
                    last=max(raw_cleans)
                    raw_cleans[last]=temporal_admit(self,raw_cleans[last],self._temporal_coarse_clean,h,last)
                    self._temporal_coarse_clean=raw_cleans[last].detach().clone()
                from .proposal_retry import retry_enabled_for_step
                retry=None
                if retry_enabled_for_step(self.cfg.coarse_rejection,h):
                    reference=raw_cleans[max(raw_cleans)]
                    retry=lambda level,attempt:self._retry_coarse_proposal(z,t,h,level,reference,attempt,prompt)
                if self.cfg.coarse_rejection.repair_enabled:
                    from .repair_admission import admit_with_repair
                    repair=lambda level,context,mask,attempt:self._repair_proposal(
                        proposal_z,proposal_t,h,level,raw_cleans[level],context,mask,attempt,prompt)
                    admitted=admit_with_repair(self,raw_cleans,h,repair)
                else:
                    admitted=(reject_against_coarse(self,raw_cleans,h) if retry is None else
                              reject_against_coarse(self,raw_cleans,h,retry_predictor=retry))
                for level,clean in admitted.items():
                    current=self.ops.down_state(z,level)
                    target=(clean if self.cfg.multiscale_prediction.kernel_space=='clean_proxy'
                            else ratio*current+(1-ratio)*clean).detach()
                    crops=None if coordinate else crop_views(target,views[level],b.R).detach()
                    candidates[level]=target if coordinate else crops
                    if not coordinate:
                        features[level]=self.features.local.for_views(crops,level,views[level]).detach()
                    records[level].update(admitted_clean_sha256=fingerprint(clean),target_sha256=fingerprint(target))
                    if self.cfg.multiscale_prediction.save_predictions and self.cfg.coarse_rejection.save_diagnostics:
                        folder=Path(self.cfg.logging.out_dir)/(getattr(self,'artifact_prefix','multiscale')+'_scale_predictions')
                        path=folder/f'{h:02d}_level{level}_admitted.pt'
                        torch.save(dict(clean=clean.detach().cpu(),step=h,level=level,
                                        outer_t=float(t),target_t=float(next_t)),path)
                        records[level]['admitted_latent_path']=str(path)
        if persistent:
            from .scale_trajectories import scale_time
            # Commit only after ALL scales have passed the existing rejection
            # pass; never carry raw rejected proposals or downsample the newly
            # coordinated canvas back into an existing trajectory.
            accepted=admitted if rejection else raw_cleans
            for level,(state,s) in scale_inputs.items():
                next_s=scale_time(next_t,level)
                target=self._scale_trajectories.advance(state,accepted[level],s,next_s)
                self.log.setdefault('scale_trajectory_updates',[]).append(dict(
                    step=h,level=level,packed_side=state.shape[-1],t=s,t_next=next_s,
                    source='admitted_prediction',rejection_enabled=rejection,
                    input_sha256=fingerprint(state),admitted_sha256=fingerprint(accepted[level]),
                    next_state_sha256=fingerprint(target),new_noise_draws=0))
        return views,candidates,features

    def _initialize_from_candidates(self,carried,h):
        result=super()._initialize_from_candidates(carried,h)
        self.log['drift_initializations'][-1].update(optimization_space=self.cfg.multiscale_prediction.kernel_space,target_t=self._multiscale_times[h+1])
        return result

    def _coordinate_targets(self,z,targets,weights,h):
        from canvasdrift_common.coordination import coordinate_targets
        return coordinate_targets(z,targets,self.ops,weights)

    def _drift_step(self,z,c,t,h,emb,seed,anchor,ref,beta,fine_weight,artifacts):
        if self._multiscale_next is not None:raise RuntimeError('Unconsumed multiscale next state')
        if self._multiscale_times is None or not math.isclose(t,self._multiscale_times[h],abs_tol=1e-7):
            raise RuntimeError('Independent-scale candidate time differs from sampler time')
        next_t=self._multiscale_times[h+1]
        scales=self.cfg.scales
        weights=self.cfg.multiscale_prediction.coarse_weights
        count=self.cfg.proposal_level_count()-1
        coarse=list(weights[h]) if weights is not None else list(scales.alpha_coarse[:count])
        if len(coarse)!=count:
            raise ValueError('One correction weight is required per active coarse proposal')
        self.cfg.scales=replace(scales,alpha_coarse=coarse)
        self.log.setdefault('multiscale_coordination',[]).append(dict(
            step=h,coarse_weights=list(self.cfg.scales.alpha_coarse),
            drift_space=self.cfg.multiscale_prediction.drift_space))
        try:
            if self.cfg.multiscale_prediction.update_mode=='cross_scale':
                # This branch bypasses ClearNoTweedie._drift_step, which normally
                # scopes the carried estimate used by proposal-only SNR gains.
                # It is conditioning only: coordinate_targets still starts at z.
                self._proposal_clean=c.detach()
                self._drift_noisy_state=z.detach()
                try:
                    with timed(self.log,'candidate_prediction',self.device,hr=h):
                        _,targets,_=self._candidates(z,t,h,emb,seed)
                finally:
                    self._proposal_clean=None
                    self._drift_noisy_state=None
                with timed(self.log,'cross_scale_update',self.device,hr=h):
                    optimized,stats=self._coordinate_targets(z,targets,[fine_weight]+self.cfg.scales.alpha_coarse,h)
                self.log.setdefault('cross_scale_updates',[]).append(dict(step=h,**stats))
                self._report(f'  cross-scale update: one pass, local drift OFF, displacement {stats["displacement_norm"]:.4g}')
            else:
                optimized=super()._drift_step(z,c,t,h,emb,seed,anchor,ref,beta,fine_weight,artifacts).detach()
        finally:
            self.cfg.scales=scales
        if self.cfg.multiscale_prediction.kernel_space=='clean_proxy':
            clean=optimized
            target=consensus_step(z,clean,t,next_t).detach()
        else:
            target=optimized
            clean=effective_clean(z,target,t,next_t)
        if self.cfg.multiscale_prediction.save_predictions and self.cfg.coarse_rejection.save_diagnostics:
            folder=Path(self.cfg.logging.out_dir)/(getattr(self,'artifact_prefix','multiscale')+'_scale_predictions')
            path=folder/f'{h:02d}_coordinated.pt'
            torch.save(dict(noisy_state=z.detach().cpu(),clean=clean.detach().cpu(),
                            step=h,outer_t=float(t),target_t=float(next_t),
                            weights=[fine_weight]+coarse),path)
            self.log.setdefault('coordination_diagnostics',[]).append(dict(step=h,path=str(path)))
        self.log.setdefault('target_state_updates',[]).append(dict(step=h,t=float(t),t_next=float(next_t),
            kernel_space=self.cfg.multiscale_prediction.kernel_space,
            direct_next_state=True,effective_clean_roundtrip_max_abs=float((consensus_step(z,clean,t,next_t)-target).abs().max()),
            displacement_norm=float((target-z).norm())))
        self._multiscale_next=target
        return clean

    def _advance_state(self,z,clean,t,next_t):
        if self._multiscale_next is None:raise RuntimeError('Missing optimized multiscale next state')
        result=self._multiscale_next;self._multiscale_next=None
        return result

    def run(self,prompt,seed=None):
        factors=self.cfg.multiscale_prediction.down_factor_by_step
        pg=self.cfg.progressive
        count=(len(pg.stage_sizes) if pg.stage_sizes else pg.mid_steps+self.cfg.hr_steps) if pg.enabled else self.cfg.hr_steps
        if factors is not None and len(factors)!=count:
            raise ValueError('down_factor_by_step needs one factor per post-LR interval')
        self._multiscale_times=None;self._multiscale_next=None
        self._scale_trajectories.clear()
        self._temporal_coarse_clean=None
        try:
            result=super().run(prompt,seed)
            expected=sum(row['levels'] for row in self.log['resolution_steps'])
            retries=sum(row['extra_velocity_predictions'] for row in self.log.get('coarse_rejection',[]))
            repairs=sum(row['velocity_predictions'] for row in self.log.get('masked_repair_predictions',[]))
            if retries!=len(self.log.get('coarse_retry_predictions',[]))+repairs:
                raise RuntimeError('Retry prediction and admission counters disagree')
            expected+=retries
            if self.log['hr_view_predictions']!=expected:
                raise RuntimeError('Expected one initial prediction per scale plus recorded retries')
            if self.cfg.coarse_rejection.retry_enabled:
                self.log['coarse_retry_velocity_evals']=retries
            if self.cfg.coarse_rejection.repair_enabled:
                self.log['masked_repair_velocity_evals']=repairs
            self.log['independent_multiscale_prediction']=True
            self.log['update_mode']=self.cfg.multiscale_prediction.update_mode
            self.log['local_drift_enabled']=self.cfg.multiscale_prediction.update_mode=='drift' and self.cfg.local.enabled
            if self.cfg.multiscale_prediction.update_mode=='cross_scale' and self.log['iterations']:
                raise RuntimeError('cross_scale unexpectedly executed local drift')
            return result
        finally:
            self._multiscale_times=None;self._multiscale_next=None
            self._scale_trajectories.clear()
            self._temporal_coarse_clean=None
