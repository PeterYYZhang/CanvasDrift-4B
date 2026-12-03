"""Independent CLEAR proposal configuration; inherit the existing V4 solver."""
from dataclasses import dataclass, field
from pathlib import Path
import math
from canvasdriftv4.config import Config as V4Config, merge, read_yaml

@dataclass
class ReferenceGuard:
    enabled: bool = False
    mode: str = "blend"  # blend: per-token shrinkage; support: preserve structured regions
    support_radius_tokens: int = 8
    support_seed_threshold: float = 0.5
    support_feather_tokens: float = 1.0
    prefilter_sigma: float = 2.0  # unpacked physical latent pixels
    context_sigma: float = 8.0
    structure_low: float = 0.22
    structure_high: float = 0.30

@dataclass
class Clear:
    radii: list = field(default_factory=lambda: [16,24])
    radius_xy: list[int] | None = None  # Optional ellipse semi-axes [x,y] in packed tokens; one proposal.
    down_factor: int = 1  # 1: legacy local-only; >1: append pooled global image KV.
    down_head_chunk: int = 4  # Bound fp32 pooling scratch without changing its result.
    rope_chunk_tokens: int = 0  # 0: original; inference-only token chunks for RoPE scratch.
    offload_text_encoder: bool = False  # Keep cached prompt tensors, release encoder weights after encoding.
    token_order: str = "row_major"  # Legacy configs retain their original layout.
    tile_size: list = field(default_factory=lambda: [8,16])
    proposal_batch_size: int = 2
    backend: str = 'flex'  # dense is a bounded correctness reference only
    block_size: int = 128
    max_dense_tokens: int = 4096
    mask_cache_size: int = 8
    reuse_features: bool = True
    drift_backend: str = "batched"
    drift_chunk_rows: int = 16
    tweedie_backend: str = "eager"
    reference_source: str = "current_full"
    save_stages: bool = False
    decode_chunk_rows: int = 0  # Opt-in full-image decoder with streamed large operations.
    decode_cpu_buffers: bool = False  # Host residency for large streamed decoder activations.
    decode_fused_gpu: bool = False  # Opt-in fused large blocks/final norm with GPU-resident buffers.
    initial_size: int | None = None  # Optional LR grid; native schedule and probe windows stay unchanged.
    ntk_factor: float = 1.0
    ntk_mode: str = 'theta'  # theta: legacy base multiplier; imax: spatial NTK with PI floor.
    ntk_by_size: dict = field(default_factory=dict)  # Actual proposal pixel side -> theta multiplier.
    reference_guard: ReferenceGuard = field(default_factory=ReferenceGuard)

@dataclass
class Config(V4Config):
    clear: Clear = field(default_factory=Clear)

    def resolve(self):
        super().resolve()
        c=self.clear
        if c.ntk_mode not in ('theta','imax'):
            raise ValueError('clear.ntk_mode must be theta or imax')
        if type(c.down_factor) is not int or c.down_factor<1:
            raise ValueError('clear.down_factor must be a positive integer')
        if type(c.down_head_chunk) is not int or c.down_head_chunk<1:
            raise ValueError('clear.down_head_chunk must be a positive integer')
        if type(c.rope_chunk_tokens) is not int or c.rope_chunk_tokens<0:
            raise ValueError('clear.rope_chunk_tokens must be a nonnegative integer')
        if type(c.offload_text_encoder) is not bool:
            raise ValueError('clear.offload_text_encoder must be a boolean')
        if type(c.decode_cpu_buffers) is not bool or (c.decode_cpu_buffers and not c.decode_chunk_rows):
            raise ValueError('clear.decode_cpu_buffers requires streamed decode rows')
        if type(c.decode_fused_gpu) is not bool or (c.decode_fused_gpu and (not c.decode_chunk_rows or c.decode_cpu_buffers)):
            raise ValueError('clear.decode_fused_gpu requires streamed rows and decode_cpu_buffers=false')
        if isinstance(c.ntk_factor,bool) or not isinstance(c.ntk_factor,(int,float)) or not math.isfinite(c.ntk_factor) or c.ntk_factor<=0:
            raise ValueError('clear.ntk_factor must be finite and positive')
        if not isinstance(c.ntk_by_size,dict) or any(
            type(size) is not int or size<=0 or size%16 or isinstance(value,bool)
            or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0
            for size,value in c.ntk_by_size.items()):
            raise ValueError('clear.ntk_by_size requires positive pixel sides divisible by 16 and positive finite factors')
        if c.ntk_mode=='imax' and min([c.ntk_factor,*c.ntk_by_size.values()])<1:
            raise ValueError('I-Max NTK factors must be >= 1')
        if type(c.decode_chunk_rows) is not int or c.decode_chunk_rows<0:
            raise ValueError('clear.decode_chunk_rows must be a nonnegative integer')
        if c.initial_size is not None:
            size=c.initial_size;native=self.base_cfg.base_res
            if type(size) is not int or size<native or size%native or (size//native)&((size//native)-1):
                raise ValueError('clear.initial_size must be a power-of-two native multiple')
            if self.progressive.enabled and (self.progressive.stage_sizes or [self.progressive.mid_size])[0]<size:
                raise ValueError('clear.initial_size cannot exceed the first progressive stage')
        g=c.reference_guard
        if type(g.enabled) is not bool:raise ValueError('reference_guard.enabled must be boolean')
        if g.mode not in ('blend','support'):raise ValueError('reference_guard.mode must be blend or support')
        if type(g.support_radius_tokens) is not int or g.support_radius_tokens<0:
            raise ValueError('reference_guard.support_radius_tokens must be a nonnegative integer')
        for name in ('support_seed_threshold','support_feather_tokens'):
            value=getattr(g,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError('reference_guard.'+name+' must be finite')
        if not 0<g.support_seed_threshold<=1 or g.support_feather_tokens<0:
            raise ValueError('Reference support requires threshold in (0,1] and nonnegative feather')
        for name in ('prefilter_sigma','context_sigma','structure_low','structure_high'):
            value=getattr(g,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('reference_guard.'+name+' must be finite and nonnegative')
        if g.context_sigma<=0 or g.structure_high<=g.structure_low:
            raise ValueError('Reference guard requires positive context sigma and high > low')
        if g.enabled and (c.reference_source!='current_full' or self.optim.clean_init!='current_tweedie' or self.local.coarse_candidate_source!='current_tweedie'):
            raise ValueError('Reference guard requires current full Tweedie initialization and coarse candidate')
        if type(c.save_stages) is not bool:
            raise ValueError("clear.save_stages must be boolean")
        if c.reference_source not in ("current_full","previous_clean","first_stage_full"):
            raise ValueError("clear.reference_source must be current_full, previous_clean or first_stage_full")
        if c.reference_source in ("previous_clean","first_stage_full") and self.global_.enabled:
            raise ValueError("previous_clean experiment requires global drift disabled")
        if c.tweedie_backend not in ("eager","fused","compiled"):
            raise ValueError("clear.tweedie_backend must be eager, fused or compiled")
        if c.drift_backend not in ("reference","batched"):
            raise ValueError("clear.drift_backend must be reference or batched")
        if type(c.drift_chunk_rows) is not int or c.drift_chunk_rows<1:
            raise ValueError("clear.drift_chunk_rows must be positive")
        if type(c.reuse_features) is not bool:
            raise ValueError("clear.reuse_features must be a boolean")
        if (not isinstance(c.radii,list) or len(c.radii) not in (1,2)
            or any(type(r) is not int or r<=0 for r in c.radii) or len(set(c.radii))!=len(c.radii)):
            raise ValueError('CLEAR requires one or two distinct positive integer radii in packed tokens')
        if c.radius_xy is not None:
            if (not isinstance(c.radius_xy,list) or len(c.radius_xy)!=2
                or any(type(v) is not int or v<=0 for v in c.radius_xy) or len(c.radii)!=1):
                raise ValueError('clear.radius_xy requires positive [x,y] token radii and one proposal')
        if c.token_order not in ('row_major','tile'):
            raise ValueError('clear.token_order must be row_major or tile')
        if (not isinstance(c.tile_size,list) or len(c.tile_size)!=2
            or any(type(v) is not int or v<1 for v in c.tile_size)):
            raise ValueError('clear.tile_size must contain two positive integers')
        if type(c.proposal_batch_size) is not int or c.proposal_batch_size not in (1,2):
            raise ValueError('clear.proposal_batch_size must be 1 or 2')
        if c.backend not in ('flex','dense'):
            raise ValueError('clear.backend must be flex or dense')
        if type(c.block_size) is not int or c.block_size not in (64,128):
            raise ValueError('clear.block_size must be 64 or 128')
        for name in ('max_dense_tokens','mask_cache_size'):
            if type(getattr(c,name)) is not int or getattr(c,name)<1:
                raise ValueError('clear.'+name+' must be a positive integer')
        if self.candidate_global_kv.enabled or self.local.limit!='none':
            raise ValueError('CLEAR proposals require KV injection off and local.limit=none')
        if (self.finest_candidate_prompt!='full' or self.progressive.hr_candidate_prompt!='full'
            or self.progressive.final_candidate_prompt!='full'):
            raise ValueError('Whole-canvas CLEAR proposals use the full prompt at every scale')
        return self

def load_config(path=None,**overrides):
    cfg=Config()
    merge(cfg,read_yaml(path or Path(__file__).parent/'configs/default_4k.yaml'))
    for key,value in overrides.items():
        nested=value
        for part in reversed(key.split('.')):nested={part:nested}
        merge(cfg,nested)
    return cfg.resolve()
