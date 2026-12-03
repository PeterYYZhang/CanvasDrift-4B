import math
import torch
from canvasdriftv4_clear.pipeline import CanvasDriftV4Clear


def proposal_state(z, clean, t, gain):
    """Keep the estimated residual; increase clean/residual amplitude ratio.

    s = t / (t + gain*(1-t)); x_s = (s/t)*z + (1-s/t)*clean.
    This is a proposal heuristic, not an exact integration of the original flow.
    """
    if z.shape != clean.shape or not 0 < t <= 1 or not math.isfinite(gain) or gain < 1:
        raise ValueError('Invalid proposal state, time or amplitude gain')
    if gain == 1 or t == 1:
        return z, float(t)
    s = t / (t + gain * (1-t))
    return ((s/t)*z.float() + (1-s/t)*clean.float()).detach(), float(s)


class ClearNoTweedie(CanvasDriftV4Clear):
    def __init__(self, cfg, device='cuda', **kwargs):
        if not cfg.progressive.enabled:
            raise ValueError('NoTweedie requires progressive generation')
        super().__init__(cfg, device, **kwargs)
        self._proposal_clean = None
        self._proposal_seed = None
        self._proposal_mean = None
        self._drift_noisy_state = None

    def _vae_call_budget(self):
        from .pixel_lift import lift_count
        count=lift_count(self.cfg)
        return count,1+count

    def _resize_lift_signal(self,clean,size,ae,mode):
        if self.cfg.proposal_input.lift_space=='rgb':
            from .pixel_lift import resize_rgb_signal
            return resize_rgb_signal(self,clean,size)
        from canvasdriftv4.resolution_ops import resize_signal
        return resize_signal(clean,size,ae,mode)

    def _handoff_and_reference(self,den,cfg,prompt,seed,**kwargs):
        if self.cfg.proposal_input.lift_space=='rgb':
            kwargs['signal_resizer']=self._resize_lift_signal
        return super()._handoff_and_reference(den,cfg,prompt,seed,**kwargs)

    def _capture_clean_proposals(self, candidates, h):
        pc = self.cfg.proposal_input
        if pc.clean_init in ('proposal', 'mean') or pc.gate_reference == 'proposal':
            radius=self.cfg.proposal_input.seed_radius or max(self.cfg.clear.radii)
            self._proposal_seed=candidates[self.cfg.clear.radii.index(radius)].detach().clone()
        if pc.clean_init == 'mean':
            self._proposal_mean = candidates.float().mean(0).detach()

    def _initialize_from_candidates(self, carried, h):
        pc = self.cfg.proposal_input
        if pc.clean_init == 'noisy':
            if self._drift_noisy_state is None:
                raise RuntimeError('Missing current noisy state for drift initialization')
            clean = self._drift_noisy_state.detach().clone().float()
            source = 'current_noisy_state'
            self.log.setdefault('drift_initializations', []).append(dict(
                step=h, size=self.cfg.output_size, source=source,
                max_abs_vs_noisy_state=float((clean-self._drift_noisy_state).abs().max()),
                independent_storage=clean.data_ptr()!=self._drift_noisy_state.data_ptr(),
                change_norm_vs_carried=float((clean-carried).norm()),
                additional_velocity_predictions=0))
        elif pc.clean_init == 'carried':
            clean = carried
            source = 'previous_clean'
        elif pc.clean_init == 'mean':
            clean = self._proposal_mean
            source = 'current_clear_mean'
        else:
            clean = self._proposal_seed
            source = 'current_clear_proposal'
        if clean is None or clean.shape != carried.shape:
            raise RuntimeError('Missing aligned CLEAR proposal seed')
        radius=self.cfg.proposal_input.seed_radius or max(self.cfg.clear.radii)
        if pc.clean_init in ('proposal', 'mean'):
            self.log.setdefault('proposal_initializations',[]).append(dict(
                step=h,size=self.cfg.output_size,source=source,
                radius=radius if pc.clean_init == 'proposal' else None,
                change_norm=float((clean-carried).norm()),additional_velocity_predictions=0))
        if self.cfg.local.structure_gate.enabled:
            reference = pc.gate_reference
            if reference == 'carried':
                self._structure_reference = carried
                self._structure_reference_source = 'previous_clean'
            elif reference == 'proposal':
                if self._proposal_seed is None:
                    raise RuntimeError('Missing CLEAR proposal for rejection reference')
                self._structure_reference = self._proposal_seed
                self._structure_reference_source = 'current_clear_proposal'
            elif pc.clean_init != 'carried':
                self._structure_reference = clean
                self._structure_reference_source = source
        return clean

    def _current_clean_reference(self, *args, **kwargs):
        raise RuntimeError('NoTweedie must not predict a full-canvas reference')

    def _full_reference_velocity(self, *args, **kwargs):
        raise RuntimeError('NoTweedie must not predict a full-canvas reference velocity')

    def _drift_step(self, z, c, t, h, *args, **kwargs):
        # Fixed entrance clean; never feed inner-loop updates back into proposals.
        self._proposal_clean = c.detach()
        self._drift_noisy_state = z.detach()
        try:
            return super()._drift_step(z, c, t, h, *args, **kwargs)
        finally:
            self._proposal_clean = None
            self._proposal_seed = None
            self._proposal_mean = None
            self._drift_noisy_state = None

    @torch.no_grad()
    def _candidates(self, z, t, h, prompt, seed):
        if self._proposal_clean is None:
            raise RuntimeError('Proposal needs the current stage entrance canvas')
        gain = self.cfg.proposal_input.snr_gain[h]
        state, s = proposal_state(z, self._proposal_clean, t, gain)
        self.log.setdefault('proposal_inputs', []).append(dict(
            step=h, size=self.cfg.output_size, outer_t=float(t), proposal_t=s,
            amplitude_snr_gain=gain, source='carried_clean', additional_velocity_predictions=0))
        self._report(f'  carried-clean proposal: outer t={t:.6f}, model t={s:.6f}, amplitude gain={gain:g}')
        return super()._candidates(state, s, h, prompt, seed)

    def run(self, prompt, seed=None):
        result = super().run(prompt, seed)
        self.log['version'] = 'canvasdriftv4_clear_notweedie'
        if self.log.get('global_reference_velocity_evals', 0) or self.log['global_backwards']:
            raise RuntimeError('Unexpected full reference prediction or global backward')
        return result
