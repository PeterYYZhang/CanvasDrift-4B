"""Configuration for the four-interval FLUX.2-klein-4B sampler."""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math
from pathlib import Path

import yaml

MODEL_NAME = "flux.2-klein-4b"
DEFAULT_CONFIG = Path(__file__).with_name("configs") / "flux2_4b_4k.yaml"


@dataclass
class Attention:
    radius: int = 48
    tile_size: list[int] = field(default_factory=lambda: [8, 16])
    block_size: int = 128
    cache_size: int = 8
    ntk_factors: list[float] = field(default_factory=lambda: [1.0, 1.0, 2.0])


@dataclass
class Features:
    block: int = 4
    time: float = 0.2
    cell_pool: int = 2


@dataclass
class Verification:
    raw_thresholds: list[float] = field(default_factory=lambda: [0.97, 0.95, 0.90])
    centered_thresholds: list[float] = field(default_factory=lambda: [0.40, 0.25, 0.20])
    feather_tokens: int = 4


@dataclass
class Coordination:
    conditioning_strength: float = 0.5
    fine_weights: list[float] = field(default_factory=lambda: [0.3, 0.65, 1.0])
    coarse_weight: float = 0.05
    sigma_factor: float = 0.5
    truncate: float = 3.0


@dataclass
class Runtime:
    memory_limit_gib: float | None = 40
    decode_chunk_rows: int = 128


@dataclass
class Config:
    model_name: str = MODEL_NAME
    seed: int = 0
    native_size: int = 1024
    output_size: int = 4096
    dtype: str = "bf16"
    out_dir: str = "outputs/canvasdrift"
    attention: Attention = field(default_factory=Attention)
    features: Features = field(default_factory=Features)
    verification: Verification = field(default_factory=Verification)
    coordination: Coordination = field(default_factory=Coordination)
    runtime: Runtime = field(default_factory=Runtime)

    @property
    def native_side(self):
        return self.native_size // 16

    def to_dict(self):
        return asdict(self)

    def validate(self):
        if self.model_name != MODEL_NAME:
            raise ValueError(f"CanvasDrift requires {MODEL_NAME}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.native_size) is not int or self.native_size < 64 or self.native_size % 64:
            raise ValueError("native_size must be a positive multiple of 64")
        if type(self.output_size) is not int or self.output_size != 4 * self.native_size:
            raise ValueError("The progressive recipe requires output_size = 4 * native_size")
        if self.dtype not in ("bf16", "fp32"):
            raise ValueError("dtype must be bf16 or fp32")
        if not isinstance(self.out_dir, str) or not self.out_dir:
            raise ValueError("out_dir must be a nonempty path")
        for label, value in (
            ("attention.radius", self.attention.radius),
            ("attention.block_size", self.attention.block_size),
            ("attention.cache_size", self.attention.cache_size),
            ("features.cell_pool", self.features.cell_pool),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        if not isinstance(self.attention.tile_size, list) or len(self.attention.tile_size) != 2:
            raise ValueError("attention.tile_size must contain two positive integers")
        if any(type(n) is not int or n < 1 for n in self.attention.tile_size):
            raise ValueError("attention.tile_size must contain two positive integers")
        if self.attention.block_size not in (16, 32, 64, 128):
            raise ValueError("attention.block_size must be 16, 32, 64 or 128")
        if type(self.features.block) is not int or not 0 <= self.features.block < 5:
            raise ValueError("features.block must index one of the five double-stream blocks")
        if self.native_side % self.features.cell_pool:
            raise ValueError("features.cell_pool must divide the native token side")
        for label, value in (
            ("verification.feather_tokens", self.verification.feather_tokens),
            ("runtime.decode_chunk_rows", self.runtime.decode_chunk_rows),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        for label, values, lower, upper in (
            ("attention.ntk_factors", self.attention.ntk_factors, 1.0, math.inf),
            ("verification.raw_thresholds", self.verification.raw_thresholds, -1.0, 1.0),
            ("verification.centered_thresholds", self.verification.centered_thresholds, -1.0, 1.0),
            ("coordination.fine_weights", self.coordination.fine_weights, 1e-12, math.inf),
        ):
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError(f"{label} needs three values")
            for value in values:
                finite_number(value, label, lower, upper)
        finite_number(self.features.time, "features.time", 0, 1 - 1e-12)
        finite_number(self.coordination.conditioning_strength, "conditioning_strength", 0, 1)
        finite_number(self.coordination.coarse_weight, "coarse_weight", 0, math.inf)
        finite_number(self.coordination.sigma_factor, "sigma_factor", 0, math.inf)
        finite_number(self.coordination.truncate, "truncate", 1e-12, math.inf)
        if self.runtime.memory_limit_gib is not None:
            finite_number(self.runtime.memory_limit_gib, "memory_limit_gib", 1e-12, math.inf)
        return self


def finite_number(value, label, lower, upper):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if not lower <= value <= upper:
        raise ValueError(f"{label} must be between {lower} and {upper}")


def merge(config, values):
    if not isinstance(values, dict):
        raise ValueError("Configuration sections must be mappings")
    allowed = {item.name for item in fields(config)}
    for key, value in values.items():
        if key not in allowed:
            raise ValueError(f"Unknown configuration field: {key}")
        current = getattr(config, key)
        if is_dataclass(current):
            merge(current, value)
        else:
            setattr(config, key, value)


def load_config(path=None, **overrides):
    config = Config()
    data = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text()) or {}
    merge(config, data)
    for name, value in overrides.items():
        entry = value
        for part in reversed(name.split(".")):
            entry = {part: entry}
        merge(config, entry)
    return config.validate()
