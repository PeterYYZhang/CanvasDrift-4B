"""Keep every introduced proposal scale on the same native FLUX time knots.

The existing 1244 pipeline introduces a 1K LR prefix, a 2K stage, and two
4K stages. Its usual lower-scale proposal inputs are retimed as though they
were freshly pooled views of the current shared canvas. Here they instead
resume their own already-seeded noisy trajectories at the outer native time.
The shared cross-scale canvas, lifting, rejection, and decoding are unchanged.
"""
import math

from canvasdriftv4_clear_notweedie.multiscale import MultiscaleClearPipeline


class NativeClock1244Pipeline(MultiscaleClearPipeline):
    native_scale_clock = True

    def __init__(self, cfg, device='cuda', **kwargs):
        b = cfg.base_cfg.base_res
        m = cfg.multiscale_prediction
        if (cfg.output_size != 4 * b or cfg.progressive.mid_size != 2 * b
                or cfg.lr_steps != 1 or cfg.progressive.mid_steps != 1
                or cfg.hr_steps != 2 or cfg.progressive.stage_sizes is not None
                or m.direct_start or not m.bottom_up or m.state_source != 'persistent'
                or m.persistent_seed != 'lr_prefix' or m.schedule_size is not None
                or m.lr_schedule_size is not None):
            raise ValueError('Native-clock experiment requires 1K/2K/4K/4K persistent 1244')
        super().__init__(cfg, device, **kwargs)

    def run(self, prompt, seed=None):
        result = super().run(prompt, seed)
        steps = self.log['resolution_steps']
        expected_sizes = [self.cfg.base_cfg.base_res * x for x in (2, 4, 4)]
        if [row['size'] for row in steps] != expected_sizes:
            raise RuntimeError('Unexpected 1244 resolution order')
        if self.log['lr_velocity_evals'] != 1 or self.log['hr_view_predictions'] != 8:
            raise RuntimeError('Expected one 1K prefix and 2+3+3 scale predictions')
        if self.log['decode_calls'] != 1 or self.log['vae_encode_calls'] != 0:
            raise RuntimeError('Unexpected VAE call in native-clock 1244')
        for row in self.log['clear_proposals']:
            if row['scale_clock'] != 'native_absolute' or not math.isclose(
                    row['model_t'], row['outer_t'], rel_tol=0, abs_tol=1e-7):
                raise RuntimeError('A lower scale left the native sampling clock')
            if row['trajectory']['retimed']:
                raise RuntimeError('A private lower-scale trajectory was retimed')
        self.log['version'] = 'native_clock_1244_experiment'
        return result
