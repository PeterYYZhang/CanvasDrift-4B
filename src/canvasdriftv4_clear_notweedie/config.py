from dataclasses import dataclass, field
from pathlib import Path
import math
from canvasdriftv4.config import merge, read_yaml
from canvasdriftv4_clear.config import Config as ClearConfig


@dataclass
class ProposalInput:
    # Multiplier of signal/noise AMPLITUDE ratio, not power SNR.
    snr_gain: list = field(default_factory=lambda: [1.0, 4.0, 1.0])
    clean_init: str = 'carried'  # carried | proposal | mean | noisy; drift canvas initial value
    seed_radius: int | None = None  # None uses the largest existing CLEAR radius.
    max_radius: int | None = None  # Optional hard limit on every CLEAR proposal.
    gate_reference: str = 'initialization'  # initialization | carried | proposal
    lift_space: str = 'latent'  # latent | rgb; only resolution boundaries
    rgb_interpolation: str = 'bilinear'
    rgb_conv_threshold_elements: int = 2**28


@dataclass
class NativeCandidate:
    enabled: bool = False
    source_steps: int = 1  # Candidate only: continue the same native trajectory; LR1 handoff is unchanged.
    kernel_space: str = 'next_state'  # next_state | clean_proxy (remove the shared fixed state before matching)
    mixing: str = 'joint'  # joint softmax | separately normalized candidate families
    native_mass: float = 0.25  # Used only by mixing=balanced; window mass is 1-native_mass.
    refine_gain: float | None = None  # Optional extra SAME-radius CLEAR prediction from stronger native signal.


@dataclass
class MultiscalePrediction:
    enabled: bool = False
    bottom_up: bool = False  # Coarse prediction conditions the next finer noisy proposal input.
    bottom_up_strength: float = 1.0
    state_source: str = 'shared'  # shared | persistent; proposal inputs only
    persistent_seed: str = 'shared'  # shared | lr_prefix; seed native trajectory from actual LR noisy endpoint
    scale_clock: str = 'pooled_corrected'  # pooled_corrected | shared; model times for bottom-up trajectories.
    persistent_levels_by_step: list | None = None  # None: all; otherwise relative input levels per post-LR step. Cache all admitted scales.
    temporal_coarse_rejection: bool = False  # Check the reference scale against its own previous admitted clean.
    update_mode: str = 'drift'  # drift | cross_scale (one deterministic target update)
    direct_start: bool = False  # Start at output resolution and t=1; no LR or lifting.
    save_predictions: bool = False  # Detached latent diagnostics only; no extra model/VAE calls.
    kernel_space: str = 'next_state'  # next_state | clean_proxy; both initialize from z_t.
    drift_space: str = 'physical'  # physical | packed_box; latter matches model-input pooling.
    coarse_weights: list | None = None  # Optional alpha_coarse per post-LR interval.
    down_factor_by_step: list[int] | None = None  # Proposal attention only; None preserves clear.down_factor.
    full_attention_by_step: list[bool] | None = None  # Post-LR intervals; native LR already uses full attention.
    full_attention_by_size: dict = field(default_factory=dict)  # Proposal-view pixels -> unmasked full attention.
    initial_full_attention: bool = False  # Explicit full attention for an enlarged initial grid.
    radius_by_size: dict = field(default_factory=dict)  # Proposal-view pixels -> packed-token radius.
    schedule_size: int | None = None  # Pixel side for the native FLUX schedule shift; None keeps 1K.
    lr_schedule_size: int | None = None  # Optional separate LR shift; retime the lifted state to schedule_size.
    retime_after_lift: bool = True  # False retains the LR handoff time and the later outer schedule knots.
    min_size: int | None = None  # Smallest proposal view in pixels; independent of the schedule/native window.


@dataclass
class CoarseRejection:
    enabled: bool = False
    enabled_by_step: list | None = None  # Globally indexed post-LR stages; false skips probes too.
    save_diagnostics: bool = False  # Score/mask tensors only; no extra model or VAE calls.
    cell_pool: int = 2
    min_cosine: float = 0.9
    centered_min_cosine: float | None = 0.2
    min_cosine_by_step: list | None = None
    min_cosine_offset_by_size: dict = field(default_factory=dict)  # Actual proposal pixels -> ordinary-threshold offset, at every stage.
    centered_min_cosine_by_step: list | None = None
    feather_tokens: int = 4  # Feather only on the accepted side of a boundary.
    boundary_mode: str = 'feather'  # feather | hard_margin (replace the entire feather footprint)
    boundary_mode_by_step: list[str] | None = None
    boundary_scope: str = 'all'  # all | finest; other levels retain ordinary feathering
    fallback_source: str = 'coarsest'  # coarsest | nearest_admitted
    fallback_interpolation: str = 'signal_lift'  # signal_lift | packed_nearest | packed_bilinear | physical_bilinear; repair only
    native_enabled: bool = False  # Additional selected-proposal check before latent reduction.
    native_enabled_by_step: list[bool] | None = None
    native_levels: list[int] = field(default_factory=lambda: [0])
    native_cell_pool: int = 4
    native_single_block: int = 19
    native_min_cosine: float = 0.0
    native_centered_min_cosine: float = 0.1
    native_centered_min_cosine_by_level: list[float] | None = None
    native_dilate_cells: int = 1
    native_chunk: int = 1
    native_tolerance_radius: int = 0  # Feature-cell Euclidean radius; no latent displacement.
    native_match_chunk_rows: int = 16
    retry_enabled: bool = False  # Re-predict rejected scales with a stronger current coarse condition.
    retry_enabled_by_step: list | None = None  # Same global post-LR indexing as enabled_by_step.
    retry_gain_multiplier: float = 2.0  # Multiply the original proposal amplitude gain per attempt.
    retry_max_attempts: int = 1
    # coarse_fallback explicitly keeps the legacy behavior after bounded retries;
    # error stops without a final image if any rejected cells remain.
    retry_failure: str = 'coarse_fallback'
    # Conditional repair denoises rejected regions in the proposal's own
    # coordinates while preserving accepted high-resolution context. Bounded
    # repair is strict: unresolved rejection raises, never coarse-fills.
    repair_enabled: bool = False
    repair_steps: int = 4
    repair_max_attempts: int = 1
    repair_dilate_cells: int = 1
    repair_save_diagnostics: bool = True


@dataclass
class ImageReference:
    enabled: bool = False
    path: str | list[str] | None = None
    mode: str = 'auto'  # auto | global | aligned_local
    time_id: int = 10


@dataclass
class Config(ClearConfig):
    aspect_ratio: list[int] = field(default_factory=lambda: [1,1])  # width:height; output_size is height
    proposal_input: ProposalInput = field(default_factory=ProposalInput)
    native_candidate: NativeCandidate = field(default_factory=NativeCandidate)
    multiscale_prediction: MultiscalePrediction = field(default_factory=MultiscalePrediction)
    coarse_rejection: CoarseRejection = field(default_factory=CoarseRejection)
    image_reference: ImageReference = field(default_factory=ImageReference)

    def _allows_direct_noise_start(self):
        return self.multiscale_prediction.enabled and self.multiscale_prediction.direct_start is True

    def _allows_boundary_mid(self):
        # 1144 has one native proposal; 1444 starts at the final canvas size.
        return self.multiscale_prediction.enabled and self.multiscale_prediction.update_mode=='cross_scale'

    def proposal_level_count(self, size=None):
        """Count active proposal views without changing native sampling geometry."""
        if not self.multiscale_prediction.enabled:
            return self.base_cfg.L + 1
        minimum = self.multiscale_prediction.min_size or self.base_cfg.base_res
        return ((self.output_size if size is None else size) // minimum).bit_length()

    def resolve(self):
        super().resolve()
        ref=self.image_reference
        if type(ref.enabled) is not bool or ref.mode not in ('auto','global','aligned_local'):
            raise ValueError('image_reference needs boolean enabled and valid mode')
        if ref.path is not None and not (
            (isinstance(ref.path,str) and bool(ref.path.strip())) or
            (isinstance(ref.path,list) and bool(ref.path) and
             all(isinstance(path,str) and bool(path.strip()) for path in ref.path))):
            raise ValueError('image_reference.path must be a path or nonempty list of paths')
        if type(ref.time_id) is not int or ref.time_id<1:
            raise ValueError('image_reference.time_id must be a positive integer')
        if ref.enabled and (self.model_name!='flux.2-klein-4b' or not self.multiscale_prediction.enabled
                            or self.aspect_ratio!=[1,1] or self.clear.down_factor!=1):
            raise ValueError('Image reference currently supports the square 4B multiscale recipe without pooled CLEAR KV')
        if (not isinstance(self.aspect_ratio,list) or len(self.aspect_ratio)!=2
                or any(type(v) is not int or v<1 for v in self.aspect_ratio)):
            raise ValueError('aspect_ratio must contain positive integer width:height')
        aw,ah=self.aspect_ratio
        if aw!=ah:
            m=self.multiscale_prediction
            if not (m.enabled and m.bottom_up and m.update_mode=='cross_scale'
                    and m.state_source=='persistent' and m.persistent_seed=='lr_prefix'
                    and self.lr_steps==1 and not self.local.enabled and not self.global_.enabled
                    and not self.anchor.enabled and not self.reference.enabled
                    and self.proposal_input.clean_init=='noisy' and self.proposal_input.lift_space=='latent'
                    and self.base_cfg.signal_lift in ('packed_bilinear', 'packed_nearest')
                    and self.base_cfg.noise_lift=='packed'
                    and self.coarse_rejection.fallback_interpolation in ('packed_bilinear', 'packed_nearest')):
                raise ValueError('Rectangular inference requires the final packed bottom-up noisy-state method')
            initial=self.clear.initial_size or self.base_cfg.base_res
            sizes=[self.output_size,initial,self.progressive.mid_size,m.min_size or self.base_cfg.base_res]
            if any(h*aw%ah or (h*aw//ah)%16 for h in sizes):
                raise ValueError('Every stage width must be an integer multiple of 16 pixels')
            if self.finest_candidate_prompt!='full' or self.progressive.hr_candidate_prompt!='full' or self.progressive.final_candidate_prompt!='full':
                raise ValueError('Rectangular final method uses full prompt at every scale')
            if self.clear.save_stages or m.save_predictions or m.schedule_size is not None or m.lr_schedule_size is not None:
                raise ValueError('Rectangular final method keeps the native schedule and final-only outputs')
        rejection=self.coarse_rejection
        if type(rejection.enabled) is not bool:
            raise ValueError('coarse_rejection.enabled must be boolean')
        if type(rejection.save_diagnostics) is not bool:
            raise ValueError('coarse_rejection.save_diagnostics must be boolean')
        if type(rejection.retry_enabled) is not bool:
            raise ValueError('coarse_rejection.retry_enabled must be boolean')
        gain_multiplier=rejection.retry_gain_multiplier
        if (type(gain_multiplier) not in (int,float)
                or not math.isfinite(gain_multiplier) or gain_multiplier<=1):
            raise ValueError('coarse_rejection.retry_gain_multiplier must be finite and > 1')
        if type(rejection.retry_max_attempts) is not int or rejection.retry_max_attempts<1:
            raise ValueError('coarse_rejection.retry_max_attempts must be a positive integer')
        if rejection.retry_failure not in ('coarse_fallback','error'):
            raise ValueError('coarse_rejection.retry_failure must be coarse_fallback or error')
        for key in ('repair_enabled','repair_save_diagnostics'):
            if type(getattr(rejection,key)) is not bool:
                raise ValueError(f'coarse_rejection.{key} must be boolean')
        for key,minimum in (('repair_steps',2),('repair_max_attempts',1),('repair_dilate_cells',0)):
            value=getattr(rejection,key)
            if type(value) is not int or value<minimum:
                raise ValueError(f'coarse_rejection.{key} must be an integer >= {minimum}')
        if rejection.repair_enabled and rejection.retry_enabled:
            raise ValueError('Conditional repair and coarse-conditioned proposal retry are mutually exclusive')
        if (type(rejection.cell_pool) is not int or rejection.cell_pool<1
                or self.base_cfg.R%rejection.cell_pool):
            raise ValueError('coarse_rejection.cell_pool must divide the native token side')
        for value in (rejection.min_cosine,rejection.centered_min_cosine):
            if value is not None and (type(value) not in (float,int) or not math.isfinite(value) or not -1<=value<=1):
                raise ValueError('Coarse rejection cosine thresholds must be finite and in [-1,1]')
        if rejection.min_cosine is None or type(rejection.feather_tokens) is not int or rejection.feather_tokens<0:
            raise ValueError('Coarse rejection needs an absolute threshold and nonnegative feather_tokens')
        if rejection.boundary_mode not in ('feather','hard_margin'):
            raise ValueError('coarse_rejection.boundary_mode must be feather or hard_margin')
        if rejection.boundary_scope not in ('all','finest'):
            raise ValueError('coarse_rejection.boundary_scope must be all or finest')
        gate_steps=(len(self.progressive.stage_sizes or
                    [self.progressive.mid_size]*self.progressive.mid_steps+[self.output_size]*self.hr_steps)
                    if self.progressive.enabled else self.hr_steps)
        for key,allow_none in (('enabled_by_step',False),('retry_enabled_by_step',False),('native_enabled_by_step',False),
                               ('min_cosine_by_step',False),('centered_min_cosine_by_step',True),('boundary_mode_by_step',False)):
            values=getattr(rejection,key)
            if values is not None:
                # Internal progressive stage copies disable `progressive`
                # while retaining globally indexed schedules. Validate the
                # exact total on the public progressive config, and require
                # enough entries on those stage copies / direct configs.
                if (not isinstance(values,list) or not values
                    or (self.progressive.enabled and len(values)!=gate_steps)
                    or (not self.progressive.enabled and len(values)<gate_steps)):
                    raise ValueError(f'coarse_rejection.{key} needs one value per post-LR stage')
                for value in values:
                    if key=='boundary_mode_by_step':
                        if value not in ('feather','hard_margin'):
                            raise ValueError('coarse_rejection.boundary_mode_by_step entries must be feather or hard_margin')
                        continue
                    if key in ('enabled_by_step','retry_enabled_by_step','native_enabled_by_step'):
                        if type(value) is not bool:
                            raise ValueError(f'coarse_rejection.{key} entries must be boolean')
                        continue
                    if allow_none and value is None:continue
                    if type(value) not in (float,int) or not math.isfinite(value) or not -1<=value<=1:
                        raise ValueError(f'Invalid coarse_rejection.{key} threshold')
        offsets=rejection.min_cosine_offset_by_size
        if not isinstance(offsets,dict):
            raise ValueError('min_cosine_offset_by_size must be a mapping')
        for size,offset in offsets.items():
            native=self.base_cfg.base_res
            if (type(size) is not int or size<native or size%native
                    or (size//native)&((size//native)-1)
                    or type(offset) not in (int,float) or not math.isfinite(offset)):
                raise ValueError('min_cosine_offset_by_size needs native power-of-two pixel sizes and finite offsets')
            thresholds=rejection.min_cosine_by_step or [rejection.min_cosine]
            if any(not -1<=threshold+offset<=1 for threshold in thresholds):
                raise ValueError('Size-adjusted rejection thresholds must remain in [-1,1]')
        if rejection.fallback_source not in ('coarsest', 'nearest_admitted'):
            raise ValueError('coarse_rejection.fallback_source must be coarsest or nearest_admitted')
        if rejection.fallback_interpolation not in ('signal_lift', 'packed_nearest', 'packed_bilinear', 'physical_bilinear'):
            raise ValueError('coarse_rejection.fallback_interpolation must be signal_lift, packed_nearest, packed_bilinear or physical_bilinear')
        if rejection.enabled and (not self.multiscale_prediction.enabled or self.base_cfg.L<1):
            raise ValueError('Coarse rejection requires independent multiscale proposals')
        if type(rejection.native_enabled) is not bool:
            raise ValueError('coarse_rejection.native_enabled must be boolean')
        if (not isinstance(rejection.native_levels,list) or not rejection.native_levels
                or any(type(level) is not int or level<0 for level in rejection.native_levels)
                or len(set(rejection.native_levels))!=len(rejection.native_levels)):
            raise ValueError('coarse_rejection.native_levels must be distinct nonnegative integers')
        for key,minimum in [('native_cell_pool',1),('native_single_block',0),('native_dilate_cells',0),('native_chunk',1),
                            ('native_tolerance_radius',0),('native_match_chunk_rows',1)]:
            value=getattr(rejection,key)
            if type(value) is not int or value<minimum:
                raise ValueError(f'coarse_rejection.{key} must be an integer >= {minimum}')
        if rejection.native_enabled and self.base_cfg.R%rejection.native_cell_pool:
            raise ValueError('native_cell_pool must divide the native token side')
        for key in ('native_min_cosine','native_centered_min_cosine'):
            value=getattr(rejection,key)
            if type(value) not in (int,float) or not math.isfinite(value) or not -1<=value<=1:
                raise ValueError(f'coarse_rejection.{key} must be finite and in [-1,1]')
        native_thresholds=rejection.native_centered_min_cosine_by_level
        if native_thresholds is not None:
            if (not isinstance(native_thresholds,list)
                    or len(native_thresholds)<=max(rejection.native_levels)
                    or any(type(x) not in (int,float) or not math.isfinite(x) or not -1<=x<=1
                           for x in native_thresholds)):
                raise ValueError('native_centered_min_cosine_by_level needs a finite [-1,1] threshold for every selected level')
        if rejection.native_enabled and (not rejection.enabled or rejection.repair_enabled or rejection.retry_enabled):
            raise ValueError('Native verification requires coarse rejection without conditional repair or proposal retry')
        if rejection.retry_enabled and (
                not rejection.enabled or not self.multiscale_prediction.enabled
                or self.multiscale_prediction.direct_start or self.lr_steps<1
                or self.multiscale_prediction.update_mode!='drift'
                or self.proposal_input.clean_init!='noisy'):
            raise ValueError('Proposal retry requires enabled coarse rejection, independent drift scales, LR handoff and noisy initialization')
        if rejection.repair_enabled and (
                not rejection.enabled or not self.multiscale_prediction.enabled
                or self.multiscale_prediction.update_mode!='drift'
                or self.multiscale_prediction.kernel_space!='next_state'
                or self.proposal_input.clean_init!='noisy'):
            raise ValueError('Conditional repair requires enabled coarse rejection, independent next_state drift scales and noisy initialization')
        gains = self.proposal_input.snr_gain
        if self.proposal_input.lift_space not in ('latent','rgb'):
            raise ValueError('proposal_input.lift_space must be latent or rgb')
        if self.proposal_input.rgb_interpolation not in ('bilinear','bicubic'):
            raise ValueError('RGB lifting interpolation must be bilinear or bicubic')
        threshold=self.proposal_input.rgb_conv_threshold_elements
        if type(threshold) is not int or threshold<1:
            raise ValueError('RGB lifting convolution threshold must be a positive integer')
        if self.proposal_input.lift_space=='rgb' and not self.clear.decode_chunk_rows:
            raise ValueError('RGB lifting requires streamed VAE operations: clear.decode_chunk_rows > 0')
        if self.proposal_input.clean_init not in ('carried','proposal','mean','noisy'):
            raise ValueError('proposal_input.clean_init must be carried, proposal, mean or noisy')
        if self.proposal_input.gate_reference not in ('initialization','carried','proposal'):
            raise ValueError('proposal_input.gate_reference must be initialization, carried or proposal')
        if (self.proposal_input.clean_init=='noisy' and self.local.structure_gate.enabled
                and self.proposal_input.gate_reference=='initialization'):
            raise ValueError('Noisy initialization needs a separate clean gate reference: carried or proposal')
        cap = self.proposal_input.max_radius
        if cap is not None and (type(cap) is not int or cap < 1 or max(self.clear.radii) > cap):
            raise ValueError('Every CLEAR radius must respect proposal_input.max_radius')
        radius=self.proposal_input.seed_radius
        if radius is not None and (type(radius) is not int or radius not in self.clear.radii):
            raise ValueError('proposal_input.seed_radius must be one of the configured CLEAR radii')
        if (not isinstance(gains, list) or not gains or
            any(type(g) not in (int, float) or not math.isfinite(g) or g < 1 for g in gains)):
            raise ValueError('proposal_input.snr_gain must contain finite numbers >= 1')
        if self.progressive.enabled:
            steps = len(self.progressive.stage_sizes or
                        [self.progressive.mid_size] * self.progressive.mid_steps + [self.output_size] * self.hr_steps)
            if len(gains) != steps:
                raise ValueError('proposal_input.snr_gain needs one value per post-LR stage')
        if (self.clear.reference_source != 'previous_clean' or self.reference.enabled
            or self.global_.enabled or self.global_.mu.enabled or self.clear.reference_guard.enabled
            or self.candidate_global_kv.enabled
            or self.optim.clean_init != 'previous' or self.local.coarse_candidate_source != 'noisy_view'):
            raise ValueError('NoTweedie requires carried initialization, CLEAR coarse proposals, and no full-reference consumers')
        if type(self.native_candidate.enabled) is not bool:
            raise ValueError('native_candidate.enabled must be boolean')
        if (type(self.native_candidate.source_steps) is not int or
                not 1<=self.native_candidate.source_steps<=self.reference.lr_full_steps):
            raise ValueError('native_candidate.source_steps must be between 1 and the native schedule length')
        if self.native_candidate.kernel_space not in ('next_state','clean_proxy'):
            raise ValueError('native_candidate.kernel_space must be next_state or clean_proxy')
        if self.native_candidate.mixing not in ('joint','balanced'):
            raise ValueError('native_candidate.mixing must be joint or balanced')
        mass=self.native_candidate.native_mass
        if type(mass) not in (int,float) or not math.isfinite(mass) or not 0<=mass<=1:
            raise ValueError('native_candidate.native_mass must be in [0,1]')
        gain=self.native_candidate.refine_gain
        if gain is not None and (type(gain) not in (int,float) or not math.isfinite(gain) or gain<=1):
            raise ValueError('native_candidate.refine_gain must be null or a finite amplitude gain > 1')
        if self.native_candidate.enabled:
            if self.clear.drift_backend!='batched':
                raise ValueError('Native candidate branch diagnostics require batched drift')
            if (self.lr_steps!=1 or len(self.clear.radii)!=1 or self.anchor.enabled
                    or self.proposal_input.clean_init!='noisy'
                    or self.proposal_input.lift_space!='rgb'
                    or any(g!=1 for g in gains)
                    or self.clear.initial_size not in (None,self.base_cfg.base_res)):
                raise ValueError('Native RGB candidates need native LR1, one CLEAR radius, RGB lifting, noisy initialization, gain=1 and anchor disabled')
            if self.local.structure_gate.enabled and self.proposal_input.gate_reference!='proposal':
                raise ValueError('Native target-state candidates use the window target as the gate reference')
            if self.progressive.enabled:
                sizes=self.progressive.stage_sizes or [self.progressive.mid_size]*self.progressive.mid_steps+[self.output_size]*self.hr_steps
                if sizes[0]<=self.base_cfg.base_res:
                    raise ValueError('Native RGB candidate experiment requires an initial resolution lift')
        if type(self.multiscale_prediction.enabled) is not bool:
            raise ValueError('multiscale_prediction.enabled must be boolean')
        source=self.multiscale_prediction.state_source
        bottom=self.multiscale_prediction.bottom_up
        strength=self.multiscale_prediction.bottom_up_strength
        if type(bottom) is not bool or not math.isfinite(strength) or not 0<=strength<=1:
            raise ValueError('bottom_up requires a boolean and strength in [0,1]')
        clock = self.multiscale_prediction.scale_clock
        if clock not in ('pooled_corrected', 'shared'):
            raise ValueError('scale_clock must be pooled_corrected or shared')
        if clock == 'shared' and (not bottom or self.lr_steps != 1
                                 or self.multiscale_prediction.persistent_seed != 'lr_prefix'):
            raise ValueError('Shared scale time requires bottom-up trajectories seeded by the LR prefix')
        if bottom and (source!='persistent' or self.multiscale_prediction.persistent_levels_by_step is not None
                or (not self.multiscale_prediction.direct_start and (
                    self.lr_steps!=1 or self.multiscale_prediction.persistent_seed!='lr_prefix'))
                or self.local.enabled or self.multiscale_prediction.kernel_space!='next_state'
                or self.multiscale_prediction.temporal_coarse_rejection
                or self.coarse_rejection.native_enabled
                or self.coarse_rejection.native_enabled_by_step is not None
                or self.coarse_rejection.fallback_source!='nearest_admitted'
                or self.coarse_rejection.save_diagnostics):
            raise ValueError('bottom_up requires direct noise or LR1-prefix all-persistent cross-scale proposals without local/native/temporal gates')
        seed=self.multiscale_prediction.persistent_seed
        prefix_size=self.clear.initial_size or self.base_cfg.base_res
        minimum_size=self.multiscale_prediction.min_size or self.base_cfg.base_res
        if seed not in ('shared','lr_prefix') or (seed=='lr_prefix' and (
                source!='persistent' or self.lr_steps!=1 or minimum_size!=prefix_size)):
            raise ValueError('LR-prefix trajectory seed requires persistent scales with minimum size equal to the LR1 grid')
        temporal=self.multiscale_prediction.temporal_coarse_rejection
        if type(temporal) is not bool or (temporal and (
                source!='persistent' or self.lr_steps!=1 or self.clear.initial_size is not None
                or self.multiscale_prediction.min_size not in (None,self.base_cfg.base_res))):
            raise ValueError('Temporal coarse rejection requires persistent native-minimum scales and a native LR1 prefix')
        if source not in ('shared','persistent'):
            raise ValueError('Unknown multiscale state_source')
        selected=self.multiscale_prediction.persistent_levels_by_step
        if selected is not None:
            if (source!='persistent' or not isinstance(selected,list)
                    or (self.progressive.enabled and len(selected)!=gate_steps)
                    or (not self.progressive.enabled and len(selected)<gate_steps)):
                raise ValueError('persistent_levels_by_step requires persistent state and one list per post-LR step')
            for levels in selected:
                if (not isinstance(levels,list) or any(type(l) is not int or l<0 for l in levels)
                        or len(levels)!=len(set(levels))):
                    raise ValueError('Persistent input levels must be distinct nonnegative integers')
            if self.progressive.enabled:
                sizes=self.progressive.stage_sizes or [self.progressive.mid_size]*self.progressive.mid_steps+[self.output_size]*self.hr_steps
                if any(any(l>=self.proposal_level_count(size) for l in levels)
                       for size,levels in zip(sizes,selected)):
                    raise ValueError('Persistent input level is absent at its progressive stage')
        if source=='persistent' and (
                not self.multiscale_prediction.enabled
                or self.multiscale_prediction.update_mode!='cross_scale'
                or self.proposal_input.lift_space!='latent'
                or any(g!=1 for g in self.proposal_input.snr_gain)
                or (not bottom and (not self.coarse_rejection.enabled
                    or (self.coarse_rejection.enabled_by_step is not None
                        and not all(self.coarse_rejection.enabled_by_step))))
                or self.coarse_rejection.retry_enabled or self.coarse_rejection.repair_enabled):
            raise ValueError('Persistent scales need latent cross_scale, gain 1, rejection, and no retry/conditional repair')
        schedule_size=self.multiscale_prediction.schedule_size
        native=self.base_cfg.base_res
        minimum=self.multiscale_prediction.min_size
        if minimum is not None and (
                not self.multiscale_prediction.enabled or type(minimum) is not int
                or not native<=minimum<=self.output_size or minimum%native
                or (minimum//native)&((minimum//native)-1)):
            raise ValueError('min_size needs independent scales and a power-of-two native size up to output_size')
        if minimum is not None and minimum!=native and self.multiscale_prediction.update_mode!='cross_scale':
            raise ValueError('A larger min_size currently requires cross_scale updates')
        if schedule_size is not None and (
                not self.multiscale_prediction.enabled or type(schedule_size) is not int
                or not native<=schedule_size<=self.output_size or schedule_size%native
                or (schedule_size//native)&((schedule_size//native)-1)):
            raise ValueError('schedule_size needs independent scales and a power-of-two native size up to output_size')
        lr_size=self.multiscale_prediction.lr_schedule_size
        retime=self.multiscale_prediction.retime_after_lift
        if type(retime) is not bool or (not retime and lr_size is None):
            raise ValueError('retime_after_lift must be boolean; disabling it needs lr_schedule_size')
        if lr_size is not None and (
                not self.multiscale_prediction.enabled or type(lr_size) is not int
                or not native<=lr_size<=self.output_size or lr_size%native
                or (lr_size//native)&((lr_size//native)-1)
                or self.multiscale_prediction.direct_start or self.lr_steps<1):
            raise ValueError('lr_schedule_size needs an LR prefix and a power-of-two native size up to output_size')
        radii=self.multiscale_prediction.radius_by_size
        if not isinstance(radii,dict):
            raise ValueError('multiscale_prediction.radius_by_size must be a mapping')
        for size,radius in radii.items():
            native=self.base_cfg.base_res
            if (type(size) is not int or size<native or size%native
                    or (size//native)&((size//native)-1)
                    or type(radius) is not int or radius<1):
                raise ValueError('radius_by_size needs power-of-two native pixel sizes and positive integer token radii')
        if radii and not self.multiscale_prediction.enabled:
            raise ValueError('radius_by_size requires independent multiscale proposals')
        if radii and (cap is None or max(radii.values())>cap):
            raise ValueError('radius_by_size must respect proposal_input.max_radius')
        if self.multiscale_prediction.update_mode not in ('drift','cross_scale'):
            raise ValueError('Unknown multiscale update_mode')
        if self.multiscale_prediction.update_mode=='cross_scale' and (
                not self.multiscale_prediction.enabled or self.multiscale_prediction.kernel_space!='next_state'):
            raise ValueError('cross_scale requires independent next_state targets')
        direct=self.multiscale_prediction.direct_start
        if type(direct) is not bool:
            raise ValueError('multiscale_prediction.direct_start must be boolean')
        if direct and (not self.multiscale_prediction.enabled or self.lr_steps!=0
                or self.progressive.mid_steps!=0 or self.progressive.stage_sizes is not None
                or self.progressive.mid_handoff_t is not None
                or self.proposal_input.lift_space!='latent' or self.clear.initial_size is not None):
            raise ValueError('Direct start needs independent scales, LR0, no MID/lifting/schedule override/initial_size')
        if type(self.multiscale_prediction.save_predictions) is not bool:
            raise ValueError('multiscale_prediction.save_predictions must be boolean')
        if self.multiscale_prediction.kernel_space not in ('next_state','clean_proxy'):
            raise ValueError('multiscale_prediction.kernel_space must be next_state or clean_proxy')
        if self.multiscale_prediction.drift_space not in ('physical','packed_box'):
            raise ValueError('multiscale_prediction.drift_space must be physical or packed_box')
        weights=self.multiscale_prediction.coarse_weights
        initial_full=self.multiscale_prediction.initial_full_attention
        # initial_size is height; landscape width can exceed the native window.
        initial_edge=(None if self.clear.initial_size is None else
                      self.clear.initial_size*max(self.aspect_ratio)/self.aspect_ratio[1])
        if type(initial_full) is not bool or (initial_full and (
                not self.multiscale_prediction.enabled or self.lr_steps<1
                or initial_edge is None or initial_edge<=self.base_cfg.base_res
                or self.multiscale_prediction.direct_start)):
            raise ValueError('initial_full_attention needs independent scales, an explicit initial_size, and an LR prefix')
        full=self.multiscale_prediction.full_attention_by_step
        if full is not None:
            if (not self.multiscale_prediction.enabled or not isinstance(full,list) or not full
                    or any(type(v) is not bool for v in full)
                    or (self.progressive.enabled and len(full)!=gate_steps)
                    or (not self.progressive.enabled and len(full)<gate_steps)):
                raise ValueError('full_attention_by_step needs one boolean per post-LR interval')
        full_sizes=self.multiscale_prediction.full_attention_by_size
        if not isinstance(full_sizes,dict) or (full_sizes and not self.multiscale_prediction.enabled):
            raise ValueError('full_attention_by_size requires independent multiscale proposals and a mapping')
        for size,enabled in full_sizes.items():
            if (type(size) is not int or size>self.output_size*max(self.aspect_ratio)//self.aspect_ratio[1]
                    or size<native
                    or size%native or (size//native)&((size//native)-1)
                    or type(enabled) is not bool):
                raise ValueError('full_attention_by_size needs power-of-two native pixel sizes and boolean values')
        factors=self.multiscale_prediction.down_factor_by_step
        if factors is not None:
            if (not self.multiscale_prediction.enabled or not isinstance(factors,list) or not factors
                    or any(type(v) is not int or v<1 or self.base_cfg.R%v for v in factors)):
                raise ValueError('down_factor_by_step requires independent scales and positive native-grid divisors')
            if self.progressive.enabled:
                count=len(self.progressive.stage_sizes) if self.progressive.stage_sizes else self.progressive.mid_steps+self.hr_steps
                if len(factors)!=count:
                    raise ValueError('down_factor_by_step needs one factor per post-LR interval')
        if weights is not None and (not isinstance(weights,list) or not weights or
                any(not isinstance(row,list) or
                    any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in row)
                    for row in weights)):
            raise ValueError('multiscale_prediction.coarse_weights must be rows of finite nonnegative weights')
        if self.multiscale_prediction.enabled:
            if (self.native_candidate.enabled or self.anchor.enabled or self.local.structure_gate.enabled
                    or self.local.limit!='none' or len(self.clear.radii)!=1
                    or cap is None or cap<self.clear.radii[0] or self.proposal_input.clean_init!='noisy'
                    or self.lr_steps!=(0 if direct else 1)):
                raise ValueError('Independent scales require LR1, one capped radius, noisy initialization, no native branch/anchor/gate/limit')
            sizes=(self.progressive.stage_sizes or [self.progressive.mid_size]*self.progressive.mid_steps+[self.output_size]*self.hr_steps) if self.progressive.enabled else [self.output_size]
            for size in sizes:
                zoom=size//self.base_cfg.base_res
                if zoom<1 or zoom&(zoom-1):
                    raise ValueError('Independent scale prediction currently requires power-of-two canvas sizes')
                if minimum is not None and size<minimum:
                    raise ValueError('min_size cannot exceed any post-LR stage size')
            if self.progressive.enabled and weights is not None:
                if len(weights)!=len(sizes) or any(len(row)!=self.proposal_level_count(size)-1
                                                  for row,size in zip(weights,sizes)):
                    raise ValueError('coarse_weights needs one row per interval and one weight per coarse scale')
        return self


def load_config(path=None, **overrides):
    cfg = Config()
    merge(cfg, read_yaml(path or Path(__file__).parent / 'configs/default_4k.yaml'))
    for key, value in overrides.items():
        nested = value
        for part in reversed(key.split('.')):
            nested = {part: nested}
        merge(cfg, nested)
    return cfg.resolve()
