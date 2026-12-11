"""Use the generator's native-scale features to admit and repair fine proposals."""

import torch
import torch.nn.functional as F

from flux2.sampling import batched_prc_img, batched_prc_txt

from .latent import resize_signal


class FeatureProbe:
    def __init__(self, denoiser, cfg):
        self.den = denoiser
        self.cfg = cfg
        self.forward_calls = 0
        self.den.model.eval().requires_grad_(False)

    def start_run(self, prompt, noise):
        self.prompt = prompt.detach().to(device=self.den.device, dtype=self.den.dtype)
        self.noise = noise.detach()
        self.forward_calls = 0

    @torch.no_grad()
    def __call__(self, clean):
        value = clean[None].to(device=self.den.device)
        probe = (1 - self.cfg.time) * value + self.cfg.time * self.noise[None].to(value)
        tokens, ids = batched_prc_img(probe.to(dtype=self.den.dtype))
        context, context_ids = batched_prc_txt(self.prompt)
        time = torch.full((1,), self.cfg.time, device=self.den.device, dtype=self.den.dtype)
        hidden = self.den.model.forward_features(
            x=tokens,
            x_ids=ids,
            timesteps=time,
            ctx=context,
            ctx_ids=context_ids,
            guidance=torch.ones_like(time),
            double_block_index=self.cfg.block,
        )
        self.forward_calls += 1
        side = clean.shape[-1]
        spatial = hidden.float().transpose(1, 2).reshape(1, -1, side, side)
        grid = side // self.cfg.cell_pool
        pooled = F.adaptive_avg_pool2d(spatial, (grid, grid))
        return F.normalize(pooled, dim=1, eps=1e-6).permute(0, 2, 3, 1).contiguous()[0]


def feature_admission(feature, reference, raw_threshold, centered_threshold):
    feature = feature.float()
    reference = reference.detach().float()
    fine = F.normalize(feature, dim=-1, eps=1e-6)
    coarse = F.normalize(reference, dim=-1, eps=1e-6)
    cosine = (fine * coarse).sum(-1)
    usable = (
        torch.isfinite(feature).all(-1)
        & torch.isfinite(reference).all(-1)
        & (feature.norm(dim=-1) > 1e-6)
        & (reference.norm(dim=-1) > 1e-6)
    )
    center = torch.nan_to_num(coarse).mean(dim=(0, 1), keepdim=True)
    fine_centered, coarse_centered = fine - center, coarse - center
    centered = (
        F.normalize(fine_centered, dim=-1, eps=1e-6) * F.normalize(coarse_centered, dim=-1, eps=1e-6)
    ).sum(-1)
    identical = (fine - coarse).norm(dim=-1) <= 1e-6
    directional = (fine_centered.norm(dim=-1) > 1e-6) & (coarse_centered.norm(dim=-1) > 1e-6)
    return usable & (cosine >= raw_threshold) & (identical | (directional & (centered >= centered_threshold)))


def repair_candidate(candidate, fallback, accepted, feather_tokens):
    mask = F.interpolate(accepted.float()[None, None], size=candidate.shape[-2:], mode="nearest")[0, 0]
    weight = mask
    if feather_tokens:
        smooth = F.avg_pool2d(
            F.pad(mask[None, None], (feather_tokens,) * 4, mode="replicate"),
            2 * feather_tokens + 1,
            stride=1,
        )[0, 0]
        weight = mask * smooth
    repaired = weight[None] * candidate.float() + (1 - weight[None]) * fallback.float()
    return repaired.detach()


@torch.no_grad()
def verify_proposal(candidate, parent, level, last, step, probe, ops, cfg):
    # Both proposals are measured at native resolution, with the same prompt,
    # spatial noise and position IDs. The parent has already been admitted.
    fine_view = ops.down_state(candidate, last - level)
    parent_view = ops.down_state(parent, last - level - 1)
    positive = probe(parent_view)
    query = probe(fine_view)
    accepted = feature_admission(query, positive, cfg.raw_thresholds[step], cfg.centered_thresholds[step])
    fallback = resize_signal(parent, candidate.shape[-1])
    repaired = repair_candidate(candidate, fallback, accepted, cfg.feather_tokens)
    return repaired, float((~accepted).float().mean())
