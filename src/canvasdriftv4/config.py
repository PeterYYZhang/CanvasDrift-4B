"""Strict V4 configuration; reuse V3's frozen-model and sampling configuration."""
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
import math
import yaml
from canvasdrift_common.config import load_config as load_base

@dataclass
class Progressive:
    enabled: bool = False
    mid_size: int = 2048
    mid_steps: int = 1
    mid_window_layout: str = 'shifted'  # shifted | fixed_grid; only the 2x-native MID stage.
    stage_sizes: list | None = None  # One post-LR step per listed resolution, e.g. [2048,3072,4096].
    hr_global_budget_ratio: float | None = None  # Override only at final output resolution.
    hr_global_budget_ratios: list | None = None  # One budget per final-resolution step.
    hr_global_reference: str = 'lr'  # lr | mid | previous | current_full (one full-canvas prediction per step).
    final_candidate_prompt: str = 'full'  # Empty text only for candidates at the final canvas time step.
    hr_candidate_prompt: str = 'full'  # All candidate scales at final output resolution.
    mid_handoff_t: float | None = None  # Optional continuous MID -> HR boundary time.

@dataclass
class Reference:
    enabled: bool = True
    lr_full_steps: int = 4  # Native schedule for both handoff and reference continuation.
@dataclass
class ScaleOps:
    mode: str = 'smooth'
    sigma_factor: float = .5
    truncate: float = 3.
@dataclass
class Anchor:
    enabled: bool = True
    source: str = 'lr'  # lr: fixed handoff estimate; previous_tweedie: preceding full-view prediction.
    beta: list = field(default_factory=lambda: [4.,1.5,.5])
    op: str = 'smooth'
@dataclass
class StructureGate:
    enabled: bool = False
    min_cosine: float = .8  # Absolute threshold, never best-of-bank/quantile selection.
    centered_min_cosine: float | None = None  # Additional reference-centered structure check.
    detail_pool: int | None = None  # Optional finer admission probe, in packed tokens per cell.
    detail_min_cosine: float | None = None  # None reuses the coarse raw threshold.
    detail_start_step: int = 0  # Zero-based post-LR canvas step; includes MID steps.
    update_taper_tokens: int = 0  # Smooth the accepted-side update near rejected positions.

@dataclass
class CandidateGlobalKV:
    enabled: bool = False
    phase: list = field(default_factory=lambda: [0,0])

@dataclass
class Local:
    enabled: bool = True
    coarse_candidate_source: str = 'noisy_view'  # noisy_view | current_tweedie
    patch: int = 3
    offset_radius: int = 1
    rho: float = 1.
    temps: list = field(default_factory=lambda: [.1,.3,1.])
    temp_reduce: str = 'mean'
    feature_temp: float | None = None  # None preserves the shared-temperature kernel.
    feature_weight: float = 1.
    window_prior: str = 'hann'
    repulsion: bool = True
    limit: str = 'none'
    chunk_rows: int = 0
    texture_temp: float = 1e-4
    structure_gate: StructureGate = field(default_factory=StructureGate)
@dataclass
class Scales:
    alpha_fine: list = field(default_factory=lambda: [.3,.65,1.])
    alpha_coarse: list = field(default_factory=lambda: [1.,1.])
@dataclass
class Mu:
    enabled: bool = True
    kappa: float = .7
    quantile: float = .9
    abs_floor: float = .3
    smooth_sigma_cells: float = 1.
@dataclass
class Global:
    enabled: bool = True
    input_resolution: str = "native"  # native: downsample latent first; full: pool only after feature extraction.
    cell_pool: int = 2
    temps: list = field(default_factory=lambda: [.02,.05,.2])
    temp_reduce: str = 'sum'
    rho: float = 2.
    radius: float = 4.
    budget_ratio: float = .5
    chunk_rows: int = 256
    mu: Mu = field(default_factory=Mu)
@dataclass
class Optim:
    clean_init: str = 'previous'  # previous | current_tweedie; changes C only, never z_t.
    inner_iters: int = 4
    refresh_every: int = 1
    eta: float = .7
@dataclass
class Logging:
    out_dir: str = 'outputs/canvasdriftv4'
    json_every_iter: bool = True
@dataclass
class Numerics:
    eps: float = 1e-8
    norm_eps: float = 1e-6
    grad_floor: float = 1e-12
@dataclass
class Runtime:
    memory_limit_gib: float | None = None
    decode_backbone_offload: bool = True
    reuse_decode_buffer: bool = True

@dataclass
class Config:
    version: str = 'canvasdrift_v4'
    model_name: str = 'flux.2-klein-4b'
    finest_candidate_prompt: str = 'full'
    base: str = ''
    base_overrides: dict = field(default_factory=dict)
    output_size: int = 4096
    lr_steps: int = 1
    hr_steps: int = 3
    progressive: Progressive = field(default_factory=Progressive)
    reference: Reference = field(default_factory=Reference)
    scale_ops: ScaleOps = field(default_factory=ScaleOps)
    anchor: Anchor = field(default_factory=Anchor)
    local: Local = field(default_factory=Local)
    candidate_global_kv: CandidateGlobalKV = field(default_factory=CandidateGlobalKV)
    scales: Scales = field(default_factory=Scales)
    global_: Global = field(default_factory=Global)
    optim: Optim = field(default_factory=Optim)
    logging: Logging = field(default_factory=Logging)
    numerics: Numerics = field(default_factory=Numerics)
    runtime: Runtime = field(default_factory=Runtime)

    def scale_factor(self,level):
        return (1,2,3)[level] if self.base_cfg.zoom==3 else 2**level

    supported_models = ('flux.2-klein-4b', 'flux.2-klein-9b')

    def _allows_direct_noise_start(self):
        # Specialized pipelines must explicitly implement a no-LR entry point.
        return False

    def resolve(self):
        if self.finest_candidate_prompt not in ('full', 'empty'):
            raise ValueError('finest_candidate_prompt must be full or empty')
        if self.model_name not in self.supported_models:
            raise ValueError('model_name must be one of '+', '.join(self.supported_models))
        if not self.base:
            self.base = str(Path(__file__).resolve().parent.parent/'canvasdrift_common/configs/default_4k.yaml')
        elif (not Path(self.base).exists() and
              Path(self.base).parts[-3:]==('canvasdriftv3','configs','default_4k.yaml')):
            # Saved V4 runs used the former location of these unchanged primitive
            # defaults. Keep those configs readable after retiring the V3 package.
            self.base = str(Path(__file__).resolve().parent.parent/'canvasdrift_common/configs/default_4k.yaml')
        if not isinstance(self.base_overrides,dict): raise ValueError('base_overrides must be a mapping')
        self.base_cfg = load_base(self.base, **flatten(self.base_overrides))
        b = self.base_cfg
        if type(self.output_size) is not int or self.output_size % b.base_res:
            raise ValueError('output_size must be an integer multiple of base_res')
        b.zoom = self.output_size // b.base_res
        b.lr_steps, b.hr_steps = self.lr_steps, self.hr_steps
        b.validate()
        if (self.version != 'canvasdrift_v4' or type(self.lr_steps) is not int
            or not (0 if self._allows_direct_noise_start() else 1) <= self.lr_steps <= 3 or type(self.reference.lr_full_steps) is not int
            or self.reference.lr_full_steps <= self.lr_steps):
            raise ValueError('V4 requires LR1-LR3 handoff and an integer native schedule with remaining HR time')
        if b.lr_restart_step is not None or b.candidate_prompt != 'full' or b.candidate_context_size is not None:
            raise ValueError('V4 requires continuous native-window candidates with full prompt')
        pg=self.progressive
        if self.optim.clean_init not in ('previous','current_tweedie'):
            raise ValueError('optim.clean_init must be previous or current_tweedie')
        if self.optim.clean_init=='current_tweedie' and (pg.hr_global_reference!='current_full' or self.global_.input_resolution!='full' or self.local.limit!='none'):
            raise ValueError('current_tweedie clean_init requires current_full/full references and local.limit=none')
        kv=self.candidate_global_kv
        if type(kv.enabled) is not bool or not isinstance(kv.phase,list) or len(kv.phase)!=2 or any(type(v) is not int or v<0 for v in kv.phase):
            raise ValueError('candidate_global_kv requires boolean enabled and two nonnegative integer phase offsets')
        if kv.enabled:
            if pg.hr_global_reference!='current_full' or self.global_.input_resolution!='full' or self.local.limit!='none':
                raise ValueError('candidate_global_kv requires current_full/full references and local.limit=none')
            sizes=(pg.stage_sizes or [pg.mid_size,self.output_size]) if pg.enabled else [self.output_size]
            if any(max(kv.phase)>=size//b.base_res for size in sizes):
                raise ValueError('candidate_global_kv phase must be smaller than every stage dilation stride')
        if self.local.coarse_candidate_source not in ('noisy_view','current_tweedie'):
            raise ValueError('local.coarse_candidate_source must be noisy_view or current_tweedie')
        if self.local.coarse_candidate_source=='current_tweedie':
            if pg.hr_global_reference!='current_full' or self.global_.input_resolution!='full' or self.local.limit!='none':
                raise ValueError('current_tweedie coarse candidate requires current_full/full references and local.limit=none')
        if pg.mid_window_layout not in ('shifted','fixed_grid'):
            raise ValueError('progressive.mid_window_layout must be shifted or fixed_grid')
        gate=self.local.structure_gate
        if type(gate.enabled) is not bool:
            raise ValueError('local.structure_gate.enabled must be boolean')
        if (isinstance(gate.min_cosine,bool) or not isinstance(gate.min_cosine,(int,float))
            or not math.isfinite(gate.min_cosine) or not -1<=gate.min_cosine<=1):
            raise ValueError('local.structure_gate.min_cosine must be finite in [-1,1]')
        if gate.centered_min_cosine is not None and (
            isinstance(gate.centered_min_cosine,bool) or not isinstance(gate.centered_min_cosine,(int,float))
            or not math.isfinite(gate.centered_min_cosine) or not -1<=gate.centered_min_cosine<=1):
            raise ValueError('local.structure_gate.centered_min_cosine must be None or finite in [-1,1]')
        if gate.detail_pool is not None and (
            type(gate.detail_pool) is not int or gate.detail_pool<1 or b.R % gate.detail_pool!=0
            or gate.detail_pool>b.latent_cell):
            raise ValueError('local.structure_gate.detail_pool must divide the native window and be no larger than the local cell')
        if gate.detail_min_cosine is not None and (
            isinstance(gate.detail_min_cosine,bool) or not isinstance(gate.detail_min_cosine,(int,float))
            or not math.isfinite(gate.detail_min_cosine) or not -1<=gate.detail_min_cosine<=1):
            raise ValueError('local.structure_gate.detail_min_cosine must be None or finite in [-1,1]')
        if type(gate.detail_start_step) is not int or gate.detail_start_step<0:
            raise ValueError('local.structure_gate.detail_start_step must be a nonnegative integer')
        if type(gate.update_taper_tokens) is not int or not 0<=gate.update_taper_tokens<b.R:
            raise ValueError('local.structure_gate.update_taper_tokens must be a nonnegative integer smaller than the native window')
        if gate.enabled and (pg.hr_global_reference!='current_full' or self.global_.input_resolution!='full' or self.local.limit!='none'):
            raise ValueError('structure gate requires current_full/full references and local.limit=none')
        if self.anchor.source not in ('lr','previous_tweedie'):
            raise ValueError('anchor.source must be lr or previous_tweedie')
        if self.anchor.enabled and self.anchor.source=='previous_tweedie':
            if pg.hr_global_reference!='current_full' or self.global_.input_resolution!='full':
                raise ValueError('previous_tweedie anchor requires current_full references with full input_resolution')
        if self.global_.input_resolution not in ('native','full'):
            raise ValueError('global.input_resolution must be native or full')
        if self.global_.input_resolution=='full' and pg.hr_global_reference!='current_full':
            raise ValueError('Full-resolution global features require current_full references')
        if type(pg.enabled) is not bool or type(pg.mid_steps) is not int or pg.mid_steps<(0 if self._allows_direct_noise_start() else 1):
            raise ValueError('progressive requires boolean enabled and positive integer mid_steps')
        ratio=pg.hr_global_budget_ratio
        if ratio is not None and (isinstance(ratio,bool) or not isinstance(ratio,(int,float))
                                  or not math.isfinite(ratio) or ratio<0):
            raise ValueError('progressive.hr_global_budget_ratio must be finite and nonnegative or null')
        ratios=pg.hr_global_budget_ratios
        if ratios is not None:
            if (not isinstance(ratios,list) or len(ratios)!=self.hr_steps
                or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in ratios)):
                raise ValueError('progressive.hr_global_budget_ratios requires one finite nonnegative value per HR step')
            if ratio is not None:
                raise ValueError('Choose hr_global_budget_ratio or hr_global_budget_ratios, not both')
        if pg.hr_candidate_prompt not in ('full','empty'):
            raise ValueError('progressive.hr_candidate_prompt must be full or empty')
        handoff=pg.mid_handoff_t
        if handoff is not None:
            if isinstance(handoff,bool) or not isinstance(handoff,(int,float)) or not math.isfinite(handoff) or not 0<handoff<1:
                raise ValueError('progressive.mid_handoff_t must be finite and strictly between zero and one')
            if pg.enabled:
                from flux2.sampling import get_schedule
                start=get_schedule(self.reference.lr_full_steps,b.R**2)[self.lr_steps]
                if handoff>=start:
                    raise ValueError('progressive.mid_handoff_t must be below the LR handoff time')
        if pg.final_candidate_prompt not in ('full','empty'):
            raise ValueError('progressive.final_candidate_prompt must be full or empty')
        if pg.hr_global_reference not in ('lr','mid','previous','current_full'):
            raise ValueError('progressive.hr_global_reference must be lr, mid, previous or current_full')
        if pg.stage_sizes is not None:
            sizes=pg.stage_sizes
            if (not pg.enabled or not isinstance(sizes,list) or len(sizes)<2
                or any(type(v) is not int or v%b.base_res or v//b.base_res not in (2,3,4,8,16) for v in sizes)
                or sizes[0]<=b.base_res or sizes[-1]!=self.output_size
                or any(a>=c for a,c in zip(sizes,sizes[1:]))
                or self.hr_steps!=1 or self.local.limit!='none'):
                raise ValueError('progressive.stage_sizes requires increasing native multiples ending at output_size and hr_steps=1')
        if pg.enabled and pg.stage_sizes is None and pg.mid_steps:
            boundary_mid=(pg.mid_size in (b.base_res,self.output_size) and getattr(self,'_allows_boundary_mid',lambda:False)())
            if (type(pg.mid_size) is not int or not (boundary_mid or b.base_res<pg.mid_size<self.output_size)
                or pg.mid_size%b.base_res or pg.mid_size//b.base_res not in (1,2,4,8)
                or self.local.limit!='none'):
                raise ValueError('progressive mid_size must be a power-of-two native multiple below output_size; no local limit')
        if len(self.scales.alpha_coarse) != b.L:
            raise ValueError('alpha_coarse must have one entry per coarse level')
        for name in ('reference','anchor','local','global_'):
            if type(getattr(self,name).enabled) is not bool:
                raise ValueError(name+'.enabled must be boolean')
        for obj,key in ((self.local,'repulsion'),(self.global_.mu,'enabled'),(self.logging,'json_every_iter'),(self.runtime,'decode_backbone_offload'),(self.runtime,'reuse_decode_buffer')):
            if type(getattr(obj,key)) is not bool: raise ValueError(key+' must be boolean')
        for value,choices in ((self.scale_ops.mode,('smooth','box')),(self.anchor.op,('smooth','box')),
                              (self.local.window_prior,('hann','uniform')),(self.local.limit,('none','multidiffusion','texture_opt')),
                              (self.local.temp_reduce,('mean','sum')),(self.global_.temp_reduce,('mean','sum'))):
            if value not in choices: raise ValueError(f'Invalid option {value}')
        ints={'local.patch':self.local.patch,'global.cell_pool':self.global_.cell_pool,
              'optim.inner_iters':self.optim.inner_iters,'optim.refresh_every':self.optim.refresh_every}
        for name,value in ints.items():
            if type(value) is not int or value<1: raise ValueError(name+' must be a positive integer')
        for value in (self.local.offset_radius,self.local.chunk_rows,self.global_.chunk_rows):
            if type(value) is not int or value<0: raise ValueError('radii/chunk_rows must be nonnegative integers')
        if self.local.patch%2 != 1 or self.local.patch>b.R or b.R%self.global_.cell_pool:
            raise ValueError('patch must be odd and fit the window; cell_pool must divide native side')
        positives=[self.local.rho,self.global_.rho,self.optim.eta,self.global_.mu.abs_floor,
                   self.numerics.eps,self.numerics.norm_eps,self.numerics.grad_floor,self.scale_ops.truncate,self.local.texture_temp]
        nonneg=[self.scale_ops.sigma_factor,self.local.feature_weight,self.global_.radius,
                self.global_.budget_ratio,self.global_.mu.smooth_sigma_cells]
        for x in positives+nonneg:
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x): raise ValueError('Expected finite number')
        if any(x<=0 for x in positives) or any(x<0 for x in nonneg): raise ValueError('Invalid parameter range')
        for v in (self.global_.mu.kappa,self.global_.mu.quantile):
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('mu parameters must be finite numbers')
        if not 0<=self.global_.mu.kappa<=1 or not 0<self.global_.mu.quantile<=1: raise ValueError('Invalid mu settings')
        ft=self.local.feature_temp
        if ft is not None and (isinstance(ft,bool) or not isinstance(ft,(int,float)) or not math.isfinite(ft) or ft<=0):
            raise ValueError('local.feature_temp must be positive and finite or null')
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in self.scales.alpha_coarse):
            raise ValueError('alpha_coarse must be finite and nonnegative')
        for values in (self.local.temps,self.global_.temps,self.anchor.beta,self.scales.alpha_fine):
            if not isinstance(values,list) or not values or any(isinstance(x,bool) or not isinstance(x,(int,float)) or x<=0 or math.isnan(x) for x in values):
                raise ValueError('Expected nonempty positive lists')
        for values in (self.anchor.beta,self.scales.alpha_fine,self.scales.alpha_coarse):
            if any(not math.isfinite(v) for v in values):raise ValueError('Scale/anchor weights must be finite')
        if not isinstance(self.logging.out_dir,str) or not self.logging.out_dir:raise ValueError('logging.out_dir must be a nonempty path')
        if self.runtime.memory_limit_gib is not None:
            v=self.runtime.memory_limit_gib
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:raise ValueError('memory_limit_gib must be positive or null')
        if not self.reference.enabled: self.global_.enabled=False
        if self.scale_ops.mode=='box': self.scale_ops.sigma_factor=0.
        if self.local.limit!='none':
            self.local.feature_temp=None
            self.anchor.enabled=False; self.global_.enabled=False; self.reference.enabled=False
            self.local.repulsion=False; self.optim.eta=1.
            if self.local.limit=='multidiffusion':
                self.local.patch=1; self.local.offset_radius=0; self.local.temps=[float('inf')]
                if not getattr(self,'_limit_prior_explicit',False) and getattr(self,'_resolved_limit',None)!='multidiffusion':
                    self.local.window_prior='uniform'
            else:
                self.local.temps=[self.local.texture_temp]
        self._resolved_limit=self.local.limit
        return self

    def to_dict(self):
        result=asdict(self); result['global']=result.pop('global_')
        result['resolved_base']=asdict(self.base_cfg)
        return result

def flatten(data,prefix=''):
    result={}
    for key,value in data.items():
        name=prefix+key
        if isinstance(value,dict): result.update(flatten(value,name+'.'))
        else: result[name]=value
    return result

def merge(obj,data):
    names={f.name for f in fields(obj)}
    for key,value in data.items():
        key='global_' if key=='global' else key
        if key not in names: raise ValueError('Unknown V4 configuration key: '+key)
        current=getattr(obj,key)
        if is_dataclass(current):
            if not isinstance(value,dict): raise ValueError(key+' must be a mapping')
            merge(current,value)
        elif isinstance(current,dict) and isinstance(value,dict):
            def update_mapping(target,source):
                for k,v in source.items():
                    if isinstance(target.get(k),dict) and isinstance(v,dict):update_mapping(target[k],v)
                    else:target[k]=v
            update_mapping(current,value)
        else: setattr(obj,key,value)

def read_yaml(path,seen=None):
    path=Path(path).resolve(); seen=set() if seen is None else seen
    if path in seen: raise ValueError('Cyclic V4 configuration inheritance')
    seen.add(path); data=yaml.safe_load(path.read_text()) or {}
    if not isinstance(data,dict): raise ValueError('YAML must be a mapping')
    parent=data.pop('extends',None)
    if parent:
        base=read_yaml(path.parent/parent,seen)
        def deep(a,b):
            for k,v in b.items():
                if isinstance(v,dict) and isinstance(a.get(k),dict): deep(a[k],v)
                else: a[k]=v
        deep(base,data); data=base
    if 'base' in data and not Path(data['base']).is_absolute(): data['base']=str((path.parent/data['base']).resolve())
    return data

def load_config(path=None,**overrides):
    source=path or Path(__file__).parent/'configs/default_4k.yaml'
    cfg=Config(); merge(cfg,read_yaml(source))
    raw=yaml.safe_load(Path(source).read_text()) or {}
    cfg._limit_prior_explicit=('local.window_prior' in overrides or (path is not None and 'window_prior' in raw.get('local',{})))
    for key,value in overrides.items():
        nested=value
        for part in reversed(key.split('.')): nested={part:nested}
        merge(cfg,nested)
    return cfg.resolve()
