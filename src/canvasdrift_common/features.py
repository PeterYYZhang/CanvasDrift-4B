"""Prompt-conditioned FLUX features using one fixed spatial noise probe."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from flux2.sampling import batched_prc_img, batched_prc_txt

from .canvas import crop_views
from .latent_ops import noise_down


class FluxCellFeatures:
    """Share the frozen denoiser backbone while preserving canvas gradients."""

    backend = "flux"

    def __init__(self, den, cfg):
        self.den = den
        self.cfg = cfg
        self.model = den.model
        self.model.eval().requires_grad_(False)
        if not 0 <= cfg.t < 1:
            raise ValueError("feature probe t must be in [0, 1)")
        if cfg.chunk < 1 or cfg.grid < 1:
            raise ValueError("feature chunk and grid must be positive")
        self.forward_calls = 0
        self._prompt_emb: Tensor | None = None
        self._noise_levels: dict[int, Tensor] = {}

    def start_run(self, prompt_emb: Tensor, noise_canvas: Tensor) -> None:
        """Fix the prompt and shared Gaussian probe field for an entire run."""
        if prompt_emb.ndim != 3 or prompt_emb.shape[0] != 1:
            raise ValueError("prompt_emb must have shape [1,L,D]")
        if noise_canvas.ndim != 3 or noise_canvas.shape[0] != self.den.channels:
            raise ValueError(f"noise_canvas must have shape [{self.den.channels},H,W]")
        self._prompt_emb = prompt_emb.detach().to(device=self.den.device, dtype=self.den.dtype)
        self._noise_levels = {0: noise_canvas.detach().to(device=self.den.device).clone()}
        self.forward_calls = 0

    def for_views(self, images: Tensor, level: int, views, *, single_block_index: int | None = None) -> Tensor:
        """Map clean latent views to ``[B,G,G,D]`` normalized fp32 features.

        Candidate and canvas calls crop the same global noise field at the
        same coordinates. No randomness is sampled here. This method retains
        autograd through the input, the shared FLUX prefix, and cell pooling.
        """
        return self.for_views_grids(images, level, views, [self.cfg.grid], single_block_index=single_block_index)[self.cfg.grid]

    def for_views_grids(self, images: Tensor, level: int, views, grids, *, single_block_index: int | None = None) -> dict[int, Tensor]:
        """Pool several grids from ONE probe forward, before L2 normalization."""
        grids = list(dict.fromkeys(grids))
        def valid_grid(g):
            return (type(g) is int and g > 0 or isinstance(g,tuple) and len(g)==2
                    and all(type(v) is int and v>0 for v in g))
        if not grids or any(not valid_grid(g) for g in grids):
            raise ValueError("feature grids must be positive integers or (height,width) tuples")
        if self._prompt_emb is None:
            raise RuntimeError("start_run must be called before feature extraction")
        if images.ndim != 4 or images.shape[1] != self.den.channels:
            raise ValueError(f"images must have shape [B,{self.den.channels},R,R]")
        batch, _, height, width = images.shape
        if batch < 1 or len(views) != batch or min(height,width)<1:
            raise ValueError("features require one view per nonempty image")
        if not isinstance(level, int) or level < 0:
            raise ValueError("level must be a nonnegative integer")
        if level not in self._noise_levels:
            self._noise_levels[level] = noise_down(self._noise_levels[0], level)
        noise = self._noise_levels[level]
        features = {grid: [] for grid in grids}
        for start in range(0, batch, self.cfg.chunk):
            stop = min(start + self.cfg.chunk, batch)
            source = images[start:stop].to(device=self.den.device)
            probe_noise = (crop_views(noise, views[start:stop], height) if height==width else
                           torch.stack([noise[:,v.r:v.r+height,v.c:v.c+width]
                                        for v in views[start:stop]])).to(source)
            if probe_noise.shape != source.shape:
                raise ValueError("view coordinates extend outside the feature noise canvas")
            probe = (1 - self.cfg.t) * source + self.cfg.t * probe_noise
            tokens, ids = batched_prc_img(probe.to(dtype=self.den.dtype))
            context, context_ids = batched_prc_txt(self._prompt_emb.expand(stop - start, -1, -1))
            times = torch.full((stop - start,), self.cfg.t, device=self.den.device, dtype=self.den.dtype)
            tap_kwargs = {} if single_block_index is None else {'single_block_index': single_block_index}
            hidden = self.model.forward_features(
                x=tokens, x_ids=ids, timesteps=times,
                ctx=context, ctx_ids=context_ids, guidance=torch.ones_like(times),
                double_block_index=self.cfg.block, checkpoint_blocks=self.cfg.checkpoint,
                **tap_kwargs,
            )
            self.forward_calls += 1
            spatial = hidden.float().transpose(1, 2).reshape(stop - start, -1, height, width)
            for grid in grids:
                pooled = F.adaptive_avg_pool2d(spatial, (grid, grid) if type(grid) is int else grid)
                normalized = F.normalize(pooled, dim=1, eps=1e-6)
                features[grid].append(normalized.permute(0, 2, 3, 1).contiguous())
        return {grid: torch.cat(values, dim=0) for grid, values in features.items()}
