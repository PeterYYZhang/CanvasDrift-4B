"""The final 1K → 2K → 4K → 4K flow trajectory."""

import torch
import torch.nn.functional as F

from flux2.sampling import batched_prc_img, batched_prc_txt, get_schedule

from .attention import LocalAttention
from .decode import decode_latent
from .denoiser import FluxDenoiser
from .latent import (
    coordinate_targets,
    effective_clean,
    flow_step,
    lift_noise,
    lift_state,
    noise,
    noise_coefficients,
    resize_signal,
)
from .rope import spatial_rope
from .scale_ops import ScaleOperators
from .verification import FeatureProbe, verify_proposal


class CanvasDriftPipeline:
    def __init__(self, cfg, device="cuda", *, denoiser=None):
        self.cfg = cfg.validate()
        self.device = torch.device(device)
        self.den = denoiser or FluxDenoiser(cfg, self.device)
        self.attention = LocalAttention(cfg.attention)
        self.probe = FeatureProbe(self.den, cfg.features)
        self.ops = ScaleOperators(self.den.ae, cfg.coordination)
        self.progress = None
        self.log = {}

    def report(self, message):
        if self.progress is not None:
            self.progress(message)

    @torch.no_grad()
    def predict_clean(self, state, time, prompt):
        """One local-attention proposal in the scale's own coordinates."""
        channels, height, width = state.shape
        tokens, ids = batched_prc_img(state[None].to(device=self.device, dtype=self.den.dtype))
        order, inverse = self.attention.permutation(height, width, self.device)
        tokens, ids = tokens.index_select(1, order), ids.index_select(1, order)
        context, context_ids = batched_prc_txt(prompt.to(self.device, self.den.dtype))
        times = torch.full((1,), time, device=self.device, dtype=self.den.dtype)
        factor_index = (height // self.cfg.native_side).bit_length() - 1
        factor = self.cfg.attention.ntk_factors[factor_index]
        with spatial_rope(self.den.model, factor, height * width, self.cfg.native_side):
            with self.attention.scope(height, width, context.shape[1]):
                velocity = self.den.model(
                    x=tokens,
                    x_ids=ids,
                    timesteps=times,
                    ctx=context,
                    ctx_ids=context_ids,
                    guidance=torch.ones_like(times),
                )
        velocity = (
            velocity.index_select(1, inverse)
            .transpose(1, 2)
            .reshape(1, channels, height, width)
            .float()
            .contiguous()
        )
        clean = (state[None].float() - time * velocity).detach()[0]
        if not torch.isfinite(clean).all():
            raise RuntimeError("The model produced a non-finite proposal")
        self.den.velocity_forward_calls += 1
        self.den.velocity_view_predictions += 1
        return clean

    @torch.no_grad()
    def _step(self, state, carried, time, next_time, step, prompt, trajectories):
        last = 1 if step == 0 else 2
        accepted = {}
        inputs = {}
        records = []
        ratio = next_time / time
        for level in range(last, -1, -1):
            side = state.shape[-1] // 2**level
            if side in trajectories:
                model_input, previous_clean = trajectories[side]
            elif level == 0:
                model_input = state
                previous_clean = F.avg_pool2d(carried.float(), 1)
            else:
                raise RuntimeError("An existing scale is missing its noisy trajectory")
            if level < last:
                parent = accepted[level + 1]
                error = parent.float() - self.ops.down_state(previous_clean.float(), 1)
                delta = self.cfg.coordination.conditioning_strength * self.ops.up_delta(error, 1)
                model_input = (model_input.float() + (1 - time) * delta).detach()
            clean = self.predict_clean(model_input, time, prompt)
            rejected = 0.0
            if level < last:
                clean, rejected = verify_proposal(
                    clean,
                    accepted[level + 1],
                    level,
                    last,
                    step,
                    self.probe,
                    self.ops,
                    self.cfg.verification,
                )
            accepted[level] = clean
            inputs[level] = model_input
            records.append(
                {
                    "size": side * 16,
                    "time": time,
                    "rejected_fraction": rejected,
                }
            )
        targets = {}
        for level in range(last + 1):
            clean = accepted[level]
            targets[level] = (ratio * self.ops.down_state(state, level) + (1 - ratio) * clean).detach()
            endpoint = flow_step(inputs[level], clean, time, next_time)
            trajectories[clean.shape[-1]] = endpoint.detach(), clean.detach().clone()
        weights = [
            self.cfg.coordination.fine_weights[step],
            *([self.cfg.coordination.coarse_weight] * last),
        ]
        target = coordinate_targets(state, targets, self.ops, weights)
        carried = effective_clean(state, target, time, next_time)
        self.log["steps"].append(
            {
                "size": state.shape[-1] * 16,
                "time": time,
                "next_time": next_time,
                "proposals": records,
            }
        )
        return target, carried

    @torch.no_grad()
    def run(self, prompt, seed=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        seed = self.cfg.seed if seed is None else seed
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        cfg = self.cfg
        native_side = cfg.native_side
        final_side = cfg.output_size // 16
        self.den.model.to(self.device)
        if hasattr(self.den, "text_encoder"):
            self.den.text_encoder.to(self.device)
        self.den.reset_counters()
        self.log = {"model": cfg.model_name, "seed": seed, "steps": []}
        fixed_probe = noise(self.den.channels, final_side, seed, "feature_probe", self.device)
        embedding = self.den.encode_prompt(prompt)
        high_noise = noise(self.den.channels, final_side, seed, "handoff_noise", self.device)
        schedule = list(get_schedule(4, native_side**2))
        schedule[0], schedule[-1] = 1.0, 0.0
        self.log["schedule"] = schedule

        self.report(f"1K prefix: {schedule[0]:.6f} → {schedule[1]:.6f}")
        low = noise(self.den.channels, native_side, seed, "lr_noise", self.device)
        velocity = self.den.predict_velocity(low[None], schedule[0], embedding)[0].float()
        low = low + (schedule[1] - schedule[0]) * velocity
        time = schedule[1]
        clean = low - time * velocity
        residual = low + (1 - time) * velocity
        trajectories = {native_side: (low.detach().clone(), clean.detach().clone())}
        carried = resize_signal(clean, 2 * native_side).float()
        mid_noise = noise_coefficients(high_noise, 2)
        state = (1 - time) * carried + time * lift_noise(residual, mid_noise)
        self.probe.start_run(embedding, noise_coefficients(fixed_probe, 4))

        # Every introduced scale retains its admitted noisy endpoint. All scales
        # resume at the same native time, including after a resolution increase.
        for step, (time, next_time) in enumerate(zip(schedule[1:], schedule[2:])):
            if step == 1:
                state, carried = lift_state(state, carried, time, high_noise)
            self.report(f"{state.shape[-1] * 16}px: {time:.6f} → {next_time:.6f}")
            state, carried = self._step(state, carried, time, next_time, step, embedding, trajectories)
        self.report("Decode the final latent")
        result = decode_latent(self.den, state, cfg.runtime.decode_chunk_rows)
        self.log.update(
            velocity_predictions=self.den.velocity_view_predictions,
            feature_forwards=self.probe.forward_calls,
            decode_calls=self.den.decode_calls,
        )
        return result
