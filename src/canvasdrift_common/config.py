"""Configuration for the shared FLUX latent primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class FeatureConfig:
    block: int = 4
    t: float = 0.2
    chunk: int = 1
    checkpoint: bool = True
    grid: int = 8


@dataclass
class FusionConfig:
    mode: str = "coherent"
    coherence_weight: float = 1.0
    coherence_iters: int = 4
    seam_width: int = 1  # packed tokens; feather only agreeing candidates
    agreement_threshold: float = 0.15  # normalized latent channel RMS
    scale_consistency: float | None = 0.5  # robust cross-scale residual gate
    scale_consistency_start: float = 1.0  # fraction of HR steps; 1 = final only
    anchor_projection: bool = True
    tau_sel: float = 0.1
    win_eps: float = 0.1
    win_strength: float = 1.0


@dataclass
class PDriftConfig:
    enabled: bool = True  # P updates; target construction is retained for F
    solver: str = "exact"  # exact P/proximal or joint iterative Adam P/F
    adam_lr: float = 0.01
    adam_betas: list[float] = field(default_factory=lambda: [0.9, 0.99])
    adam_eps: float = 1e-8
    adam_warmstart: bool = True  # interpolate C towards T0 by the fine-scale weight


@dataclass
class DriftConfig:
    enabled: bool = True
    taus: list[float] = field(default_factory=lambda: [0.02, 0.05, 0.2])
    rhos: list[float] = field(default_factory=lambda: [1.0])
    spatial_radius: float | None = 1.5  # cell units; None disables the hard cutoff
    rho_F: float = 0.2
    cdist_chunk: int = 1024
    apply_every: int = 1


@dataclass
class OutputConfig:
    dir: str = "outputs/canvasdrift_shared"
    preview_res: int = 2048


@dataclass
class Config:
    seed: int = 0
    base_res: int = 1024  # pixels; smaller native windows are useful for correctness checks
    zoom: int = 4
    cell: int = 128  # pixels
    signal_lift: str = "physical_bilinear"
    noise_lift: str = "physical"
    candidate_context_size: int | str | None = None  # current-scale pixels, or "full"
    candidate_prompt: str = "full"  # full or empty; HR velocity predictions only
    lr_steps: int = 1
    lr_restart_step: int | None = None  # LR4 only: restart HR at this native prefix time
    hr_steps: int = 3
    batch_size: int = 4
    dtype: str = "bf16"
    decode_dtype: str = "bf16"
    inner_iters: int = 4  # F-gradient / exact P-proximal rounds per HR step
    refresh_every: int = 1
    proximal_step: float = 1.0  # gamma = proximal_step / sum(scale_weights)
    w_fine_start: float = 0.3
    anchor_beta: list[float] = field(default_factory=lambda: [4.0, 2.0, 1.0, 0.5])
    features: FeatureConfig = field(default_factory=FeatureConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    pdrift: PDriftConfig = field(default_factory=PDriftConfig)
    fdrift: DriftConfig = field(default_factory=DriftConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @property
    def R(self) -> int:
        """Model view side, in packed latent tokens."""
        return self.base_res // 16

    @property
    def latent_cell(self) -> int:
        return self.cell // 16

    @property
    def L(self) -> int:
        return self.zoom.bit_length() - 1

    @property
    def side(self) -> int:
        """Final latent side; output pixels have side * 16."""
        return self.zoom * self.R

    def validate(self) -> None:
        def integer(name, value, lower, upper=None):
            if type(value) is not int or value < lower or (upper is not None and value > upper):
                raise ValueError(f"{name} must be an integer in [{lower}, {upper or 'inf'}]")

        def finite(name, value, lower=0.0, inclusive=False):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < lower or (value == lower and not inclusive):
                raise ValueError(f"{name} must be {'>=' if inclusive else '>'} {lower}")

        integer("seed", self.seed, 0)
        integer("base_res", self.base_res, 64, 1024)
        integer("cell", self.cell, 16, self.base_res)
        integer("zoom", self.zoom, 2, 16)
        if self.zoom not in (2, 4, 8, 16):
            raise ValueError("zoom must be 2, 4, 8, or 16")
        if self.base_res % 64 or self.cell % 16 or self.base_res % self.cell:
            raise ValueError("base_res must be a multiple of 64 and cell; cell must be a multiple of 16")
        integer("features.grid", self.features.grid, 1)
        if self.features.grid != self.base_res // self.cell:
            raise ValueError("features.grid must equal base_res / cell")
        if self.noise_lift not in ("physical", "packed"):
            raise ValueError("noise_lift must be physical or packed")
        if self.signal_lift not in ("physical_bilinear", "packed_bilinear", "packed_nearest"):
            raise ValueError("signal_lift must be physical_bilinear, packed_bilinear or packed_nearest")
        if self.candidate_context_size is not None and self.candidate_context_size != "full":
            integer("candidate_context_size", self.candidate_context_size, self.base_res)
            if self.candidate_context_size % 16:
                raise ValueError("candidate_context_size must be a multiple of 16")
        if self.candidate_prompt not in ("full", "empty"):
            raise ValueError("candidate_prompt must be full or empty")
        if type(self.pdrift.enabled) is not bool:
            raise ValueError("pdrift.enabled must be boolean")
        if self.pdrift.solver not in ("exact", "adam"):
            raise ValueError("pdrift.solver must be exact or adam")
        finite("pdrift.adam_lr", self.pdrift.adam_lr)
        finite("pdrift.adam_eps", self.pdrift.adam_eps)
        if not isinstance(self.pdrift.adam_betas, list) or len(self.pdrift.adam_betas) != 2:
            raise ValueError("pdrift.adam_betas must be a list of two values in [0, 1)")
        for beta in self.pdrift.adam_betas:
            finite("pdrift.adam_betas", beta, inclusive=True)
            if beta >= 1:
                raise ValueError("pdrift.adam_betas must be < 1")
        if type(self.pdrift.adam_warmstart) is not bool:
            raise ValueError("pdrift.adam_warmstart must be boolean")
        integer("lr_steps", self.lr_steps, 0, 4)
        if self.lr_restart_step is not None:
            integer("lr_restart_step", self.lr_restart_step, 1, 3)
            if self.lr_steps != 4:
                raise ValueError("lr_restart_step requires a complete four-step LR trajectory")
        elif self.lr_steps == 4:
            raise ValueError("lr_steps=4 requires lr_restart_step to re-noise before HR")
        integer("hr_steps", self.hr_steps, 1)
        integer("batch_size", self.batch_size, 1)
        integer("inner_iters", self.inner_iters, 1)
        integer("refresh_every", self.refresh_every, 1)
        integer("features.block", self.features.block, 0, 4)
        integer("features.chunk", self.features.chunk, 1)
        integer("fdrift.cdist_chunk", self.fdrift.cdist_chunk, 1)
        integer("fdrift.apply_every", self.fdrift.apply_every, 1)
        integer("output.preview_res", self.output.preview_res, 1)
        if self.decode_dtype not in ("bf16", "fp32"):
            raise ValueError("decode_dtype must be bf16 or fp32")
        if self.dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError("dtype must be bf16, fp16, or fp32")
        if type(self.features.checkpoint) is not bool or type(self.fdrift.enabled) is not bool:
            raise ValueError("features.checkpoint and fdrift.enabled must be boolean")
        finite("features.t", self.features.t, inclusive=True)
        finite("w_fine_start", self.w_fine_start)
        if self.features.t >= 1 or self.w_fine_start > 1:
            raise ValueError("features.t must be < 1 and w_fine_start must be <= 1")
        finite("proximal_step", self.proximal_step)
        if self.fusion.mode not in ("coherent", "soft"):
            raise ValueError("fusion.mode must be coherent or soft")
        integer("fusion.coherence_iters", self.fusion.coherence_iters, 0)
        integer("fusion.seam_width", self.fusion.seam_width, 0)
        finite("fusion.coherence_weight", self.fusion.coherence_weight, inclusive=True)
        finite("fusion.agreement_threshold", self.fusion.agreement_threshold)
        finite("fusion.scale_consistency_start", self.fusion.scale_consistency_start, inclusive=True)
        if self.fusion.scale_consistency_start > 1:
            raise ValueError("fusion.scale_consistency_start must be <= 1")
        if self.fusion.scale_consistency is not None:
            finite("fusion.scale_consistency", self.fusion.scale_consistency)
        if type(self.fusion.anchor_projection) is not bool:
            raise ValueError("fusion.anchor_projection must be boolean")
        if self.fdrift.spatial_radius is not None:
            finite("fdrift.spatial_radius", self.fdrift.spatial_radius, inclusive=True)
        finite("fusion.win_eps", self.fusion.win_eps)
        if self.fusion.win_eps > 1:
            raise ValueError("fusion.win_eps must be <= 1")
        finite("fusion.win_strength", self.fusion.win_strength, inclusive=True)
        if not isinstance(self.fusion.tau_sel, (int, float)) or not self.fusion.tau_sel > 0:
            raise ValueError("fusion.tau_sel must be positive (inf permits window averaging)")
        finite("fdrift.rho_F", self.fdrift.rho_F, inclusive=True)
        for name, values in (("anchor_beta", self.anchor_beta), ("fdrift.taus", self.fdrift.taus)):
            if not isinstance(values, list) or not values:
                raise ValueError(f"{name} must be a nonempty list")
            for value in values:
                finite(name, value)
        if not isinstance(self.fdrift.rhos, list) or not self.fdrift.rhos:
            raise ValueError("fdrift.rhos must be a nonempty list")
        if any(not isinstance(r, (int, float)) or not r > 0 for r in self.fdrift.rhos):
            raise ValueError("fdrift.rhos must be positive (inf selects global drift)")
        if not isinstance(self.output.dir, str) or not self.output.dir:
            raise ValueError("output.dir must be a nonempty path string")


def _merge(target, values):
    if not isinstance(values, dict):
        raise ValueError("Configuration sections must be mappings")
    names = {f.name for f in fields(target)}
    for key, value in values.items():
        if key not in names:
            raise ValueError(f"Unknown V3 configuration key: {key}")
        current = getattr(target, key)
        if is_dataclass(current):
            _merge(current, value)
        else:
            setattr(target, key, value)


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Read primitive YAML and optional dotted overrides, then validate before loading models."""
    source = Path(path) if path is not None else Path(__file__).parent / "configs" / "default_4k.yaml"
    cfg = Config()
    _merge(cfg, yaml.safe_load(source.read_text()) or {})
    for key, value in overrides.items():
        nested = value
        for part in reversed(key.split(".")):
            nested = {part: nested}
        _merge(cfg, nested)
    cfg.validate()
    return cfg
