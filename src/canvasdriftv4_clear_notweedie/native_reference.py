"""Drift between CLEAR and a fixed native clean RGB image (LR1 by default).

For each clean candidate q, infer its residual against the same current state:
    e_q = (z_t - (1-t)*q)/t
    q_next = (1-t_next)*q + t_next*e_q
           = (t_next/t)*z_t + (1-t_next/t)*q.
No new random draw or global velocity prediction is made. Inferred residuals
need not be Gaussian. By default drift operates on q_next, with both candidate
families in the same coordinates. The optional clean_proxy experiment performs
the drift in Q coordinates and maps its result to Z=r*z_t+(1-r)*Q once.
"""
import hashlib
import math
import time

import torch

from canvasdrift_common.latent_ops import consensus_step,split_flow_state
from canvasdriftv4.logging_utils import timed
from canvasdriftv4.progressive import progressive_schedule
from .pipeline import ClearNoTweedie,proposal_state
from .pixel_lift import encode_resized_rgb


def target_state(z,clean,t,t_next):
    if z.shape!=clean.shape or not 0<=t_next<t<=1:
        raise ValueError('Target candidates need matching shapes and 0 <= t_next < t <= 1')
    ratio=t_next/t
    return ratio*z.float()+(1-ratio)*clean.float()


def effective_clean(z,target,t,t_next):
    if z.shape!=target.shape or not 0<=t_next<t<=1:
        raise ValueError('Effective clean needs a strictly descending interval')
    # Interface adapter only: the outer sampler receives target itself. This
    # clean estimate is retained for the next RGB lift/residual decomposition.
    if t_next==0:return target.detach()
    ratio=t_next/t
    return ((target.float()-ratio*z.float())/(1-ratio)).detach()


def fingerprint(value):
    return hashlib.sha256(value.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


class NativeRGBCandidatePipeline(ClearNoTweedie):
    def __init__(self,cfg,device='cuda',**kwargs):
        if not cfg.native_candidate.enabled:
            raise ValueError('Native RGB candidate pipeline must be explicitly enabled')
        super().__init__(cfg,device,**kwargs)
        self._reset_native_cache()

    def _reset_native_cache(self):
        self._capturing_native=False
        self._native_rgb=None
        self._native_clean_hash=None
        self._native_references={}
        self._target_times=None
        self._window_target=None
        self._next_state=None
        self.prepared_candidate_source='next_state_window_and_native_rgb'

    def _stage_sizes(self):
        pg=self.cfg.progressive
        return pg.stage_sizes or [pg.mid_size]*pg.mid_steps+[self.cfg.output_size]*self.cfg.hr_steps

    def _vae_call_budget(self):
        encodes,decodes=super()._vae_call_budget()
        # The first RGB bridge also supplies the first reference. Later sizes
        # are independently resized from the SAME native RGB, encoded once.
        separate=int(self.cfg.native_candidate.source_steps>1)
        return encodes+len(set(self._stage_sizes()))-1+separate,decodes+separate

    def _additional_lr_predictions(self):
        return self.cfg.native_candidate.source_steps-1

    def _capture_lift_rgb(self,clean,rgb):
        if not self._capturing_native:return
        if self._native_rgb is not None or clean.shape[-1]!=self.cfg.base_cfg.R:
            raise RuntimeError('Reference must be captured once from native LR1')
        self._native_rgb=rgb.detach().float().cpu().clone()
        self._native_clean_hash=fingerprint(clean)
        self.log['native_candidate_source']=dict(
            source='native_lr1_clean',source_steps=1,native_size=self.cfg.base_cfg.base_res,
            clean_sha256=self._native_clean_hash,rgb_sha256=fingerprint(self._native_rgb),
            complete_lr_denoise=False,additional_velocity_predictions=0)

    def _resize_lift_signal(self,clean,size,ae,mode):
        result=super()._resize_lift_signal(clean,size,ae,mode)
        if self._capturing_native:
            self._native_references[size]=result.detach().clone()
            self.log.setdefault('native_reference_builds',[]).append(dict(
                packed_side=size,source='initial_rgb_bridge',additional_encodes=0,
                native_clean_sha256=self._native_clean_hash,reference_sha256=fingerprint(result)))
        return result

    def _handoff_and_reference(self,den,cfg,prompt,seed,**kwargs):
        captured=[]
        if self.cfg.native_candidate.source_steps>1:
            def capture(state,t,emb):
                velocity=den.predict_velocity(state,t,emb)
                captured.append((state[0].detach().clone(),velocity[0].detach().float().clone()))
                return velocity
            kwargs['velocity_predictor']=capture
        self._capturing_native=True
        try:
            result=super()._handoff_and_reference(den,cfg,prompt,seed,**kwargs)
        finally:
            self._capturing_native=False
        if self._native_rgb is None:raise RuntimeError('Native RGB reference was not captured')
        self._target_times=progressive_schedule(result[3],self.cfg,len(self._stage_sizes()))
        steps=self.cfg.native_candidate.source_steps
        if steps>1:
            from canvasdriftv4.runtime import decode_with_policy
            handoff_hashes=[fingerprint(value) for value in result[:2]]
            if len(captured)!=1:raise RuntimeError('Only LR1 may feed the HR handoff')
            native=result[3];low,velocity=captured[0]
            low=low+(native[1]-native[0])*velocity
            for i in range(1,steps):
                velocity=den.predict_velocity(low[None],native[i],prompt)[0].float()
                low=low+(native[i+1]-native[i])*velocity
            reference,_=split_flow_state(low,native[steps],velocity)
            with torch.no_grad():rgb=decode_with_policy(self,reference)
            self.log['native_handoff_source']=self.log['native_candidate_source']
            self._native_rgb=rgb.detach().float().cpu().clone()
            self._native_clean_hash=fingerprint(reference)
            self._native_references={}
            self.log['native_reference_builds']=[]
            self.log['native_candidate_source']=dict(source=f'native_lr{steps}_clean',
                source_steps=steps,native_size=self.cfg.base_cfg.base_res,t=native[steps],
                clean_sha256=self._native_clean_hash,rgb_sha256=fingerprint(self._native_rgb),
                complete_lr_denoise=steps==len(native)-1,additional_velocity_predictions=steps-1,
                handoff_unchanged=True)
            # The initial bridge belongs to LR1; cache the separate reference
            # at the same first-stage size, then restore the model for CLEAR.
            self._native_reference(result[0].shape[-1])
            after=[fingerprint(value) for value in result[:2]]
            if after!=handoff_hashes:raise RuntimeError('Native reference continuation changed the HR handoff')
            self.log['native_handoff_integrity']=dict(before=handoff_hashes,after=after,bitwise_unchanged=True)
        return result

    @torch.no_grad()
    def _native_reference(self,side):
        cached=side in self._native_references
        if not cached:
            if self._native_rgb is None:raise RuntimeError('Missing native RGB source')
            with timed(self.log,'native_rgb_reference_encode',self.device,packed_side=side):
                reference=encode_resized_rgb(self,self._native_rgb,side)
            self._native_references[side]=reference
            self.log.setdefault('native_reference_builds',[]).append(dict(
                packed_side=side,source='fixed_native_rgb',additional_encodes=1,
                native_clean_sha256=self._native_clean_hash,reference_sha256=fingerprint(reference)))
        return self._native_references[side],cached

    @torch.no_grad()
    def _prepare_drift_proposals(self,clean,z,t,h,prompt,seed):
        if len(clean)!=1:raise RuntimeError('Expected exactly one CLEAR prediction')
        t_next=self._target_times[h+1]
        reference,cached=self._native_reference(z.shape[-1])
        native=reference
        gain=self.cfg.native_candidate.refine_gain
        if gain is not None:
            from canvasdriftv4_clear.proposals import predict_clean_pair
            state,s=proposal_state(z,reference,t,gain)
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
            start=time.perf_counter();calls=self.den.velocity_forward_calls
            native=predict_clean_pair(self,state,s,prompt)[0]
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
            self.log['hr_view_predictions']+=1
            self.log['hr_context_predictions']=self.log.get('hr_context_predictions',0)+1
            self.log.setdefault('native_refinement',[]).append(dict(step=h,size=self.cfg.output_size,
                outer_t=float(t),proposal_t=s,amplitude_snr_gain=gain,
                radii=list(self.cfg.clear.radii),predictions=1,
                model_forward_calls=self.den.velocity_forward_calls-calls,seconds=time.perf_counter()-start,
                source='fixed_native_rgb',attention='same_clear_radius',new_noise_draws=0))
        clean_kernel=self.cfg.native_candidate.kernel_space=='clean_proxy'
        self.prepared_candidate_source=('clean_proxy_window_and_native_rgb' if clean_kernel
                                        else 'next_state_window_and_native_rgb')
        pair=(torch.stack((clean[0].float(),native.float())) if clean_kernel else
              torch.stack((target_state(z,clean[0],t,t_next),target_state(z,native,t,t_next)))).detach()
        self._window_target=pair[0]
        self.log.setdefault('native_target_candidates',[]).append(dict(
            step=h,size=self.cfg.output_size,t=float(t),t_next=float(t_next),
            candidate_space='clean_proxy' if clean_kernel else 'next_state',window_predictions=1,native_candidates=1,
            native_cache_hit=cached,native_clean_sha256=self._native_clean_hash,
            reference_sha256=fingerprint(reference),
            target_reference_sha256=fingerprint(pair[1]),
            noise_rule='per_candidate_residual_from_current_state',new_noise_draws=0,
            additional_velocity_predictions=int(gain is not None),native_refined=gain is not None))
        source=('same-radius refined native RGB' if gain is not None else f'fixed native LR{self.cfg.native_candidate.source_steps} RGB')
        self._report(f'  candidates for t_next={t_next:.6f}, kernel={self.cfg.native_candidate.kernel_space}: one CLEAR + {source}')
        return pair

    def _initialize_from_candidates(self,carried,h):
        initial=super()._initialize_from_candidates(carried,h)
        self.log['drift_initializations'][-1].update(
            optimization_space=self.cfg.native_candidate.kernel_space,target_t=float(self._target_times[h+1]))
        if self.cfg.local.structure_gate.enabled:
            if self._window_target is None:raise RuntimeError('Missing next-state gate reference')
            self._structure_reference=self._window_target
            self._structure_reference_source='clear_window_'+self.cfg.native_candidate.kernel_space
        return initial

    def _filter_banks(self,banks,reference,cfg):
        result=super()._filter_banks(banks,reference,cfg)
        for stats in result.values():
            slots=stats['slots']
            if len(slots)%2:raise RuntimeError('Both branches must supply matching windows')
            half=len(slots)//2
            stats['branches']={}
            for name,group in [('window',slots[:half]),('native_rgb',slots[half:])]:
                eligible=sum(s['eligible_patches'] for s in group)
                accepted=sum(s['accepted_patches'] for s in group)
                stats['branches'][name]=dict(eligible=eligible,accepted=accepted,
                                            accepted_fraction=accepted/max(eligible,1))
        return result

    def _local_drift(self,x,bank,phi,normalizers=None):
        from canvasdriftv4_clear.local_drift import local_latent_drift
        if len(bank.slots)%2:raise RuntimeError('Native and window branches must have matching windows')
        half=len(bank.slots)//2
        labels=['window']*half+['native_rgb']*half
        nc=self.cfg.native_candidate
        masses=({'window':1-nc.native_mass,'native_rgb':nc.native_mass}
                if nc.mixing=='balanced' else None)
        return local_latent_drift(x,bank,phi,self.cfg,normalizers=normalizers,
                                  branch_labels=labels,branch_masses=masses)

    def _drift_step(self,z,c,t,h,*args,**kwargs):
        if self._next_state is not None:raise RuntimeError('Previous next state was not consumed')
        if self._target_times is None or not math.isclose(t,self._target_times[h],abs_tol=1e-7):
            raise RuntimeError('Candidate schedule differs from sampler schedule')
        t_next=self._target_times[h+1]
        try:
            optimized=super()._drift_step(z,c,t,h,*args,**kwargs).detach()
            if self.cfg.native_candidate.kernel_space=='clean_proxy':
                # Coordinate change Z=r*z+(1-r)*Q. Q_0=z implies Z_0=z
                # exactly; an update dQ corresponds to dZ=(1-r)*dQ.
                clean=optimized;target=consensus_step(z,clean,t,t_next)
            else:
                target=optimized;clean=effective_clean(z,target,t,t_next)
            reconstructed=consensus_step(z,clean,t,t_next)
            self.log.setdefault('target_state_updates',[]).append(dict(
                step=h,t=float(t),t_next=float(t_next),direct_next_state=True,
                kernel_space=self.cfg.native_candidate.kernel_space,
                effective_clean_roundtrip_max_abs=float((reconstructed-target).abs().max()),
                displacement_norm=float((target-z).norm()),
                effective_clean_norm=float(clean.norm())))
            self._next_state=target
            return clean
        finally:
            self._window_target=None

    def _advance_state(self,z,clean,t,t_next):
        if self._next_state is None:raise RuntimeError('Missing optimized next state')
        result=self._next_state
        self._next_state=None
        return result

    def run(self,prompt,seed=None):
        self._reset_native_cache()
        try:
            result=super().run(prompt,seed)
            steps=len(self._stage_sizes())
            predictions=steps*(1+int(self.cfg.native_candidate.refine_gain is not None))
            if (self.log['hr_view_predictions']!=predictions or
                    len(self.log.get('native_target_candidates',[]))!=steps or
                    len(self.log.get('target_state_updates',[]))!=steps):
                raise RuntimeError('Native candidate count mismatch')
            self.log['native_candidate_enabled']=True
            return result
        finally:
            self._reset_native_cache()
