"""V4 solver with a scoped CLEAR-only proposal backend."""
from canvasdriftv4.pipeline import CanvasDriftV4
from .attention import ClearAttention
from .proposals import predict_candidates
from .features import filter_with_reuse
from .tweedie import FullTweedie
from .rope import scaled_rope,rope_options,proposal_ntk
from contextlib import nullcontext
from canvasdriftv4.progressive import FullViewAttention
from .stages import record_stage,decode_stages
from .local_drift import local_latent_drift as batched_local_drift
from canvasdriftv4.features import fused_canvas_features

class CanvasDriftV4Clear(CanvasDriftV4):
    def __init__(self,cfg,device='cuda',**kwargs):
        if cfg.clear.reference_source in ('previous_clean','first_stage_full') and not cfg.progressive.enabled:
            raise ValueError('previous_clean reference requires progressive generation')
        if cfg.clear.reference_guard.enabled and not cfg.progressive.enabled:
            raise ValueError('Reference guard requires progressive generation')
        super().__init__(cfg,device,**kwargs)
        self.clear_attention=ClearAttention(cfg.clear)
        self._tweedie_runners={}
    def _handoff_and_reference(self,den,cfg,prompt,seed,**kwargs):
        from canvasdriftv4.reference import handoff_and_reference
        size=self.cfg.clear.initial_size
        if size is not None:
            kwargs['initial_side']=size//16
            if size!=self.cfg.base_cfg.base_res:
                kwargs['velocity_predictor']=self._full_reference_velocity
            self.log['initial_resolution']=size
            self._report(f'LR prefix at {size}px; native four-step schedule retained')
        return handoff_and_reference(den,cfg,prompt,seed,**kwargs)

    @property
    def save_stages(self):return self.cfg.clear.save_stages
    def _record_stage(self,*args,**kwargs):return record_stage(self,*args,**kwargs)
    @property
    def reuse_previous_clean(self):return self.cfg.clear.reference_source in ("previous_clean","first_stage_full")
    def reuse_clean_at_step(self,h):
        return self.reuse_previous_clean and not (self.cfg.clear.reference_source=="first_stage_full" and h==0)
    @property
    def use_fast_tweedie(self):return self.cfg.clear.tweedie_backend!="eager" or self.cfg.clear.ntk_factor!=1
    def _full_reference_velocity(self,z,t,prompt):
        mode=self.cfg.clear.tweedie_backend
        factor=(proposal_ntk(self.cfg.clear,*z.shape[-2:]) if self.cfg.clear.ntk_mode=='imax' else self.cfg.clear.ntk_factor)
        with scaled_rope(self.den.model,factor,**rope_options(self.cfg.clear,*z.shape[-2:],self.cfg.base_cfg.R)):
            if mode=="eager":
                with FullViewAttention() if self.device.type=='cuda' else nullcontext():
                    return self.den.predict_velocity(z,t,prompt)
            if mode not in self._tweedie_runners:
                self._tweedie_runners[mode]=FullTweedie(self.den,compile_blocks=mode=="compiled")
            return self._tweedie_runners[mode].predict_velocity(z,t,prompt)
    def _candidates(self,z,t,h,prompt,seed):
        return predict_candidates(self,z,t,h,prompt,seed)
    def _local_drift(self,x,bank,phi,normalizers=None):
        if self.cfg.clear.drift_backend=="reference":return super()._local_drift(x,bank,phi,normalizers)
        return batched_local_drift(x,bank,phi,self.cfg,normalizers=normalizers)
    def _filter_banks(self,banks,reference,cfg):
        if not cfg.clear.reuse_features:return super()._filter_banks(banks,reference,cfg)
        return filter_with_reuse(self,banks,reference,cfg)
    def _canvas_features(self,x,views,level,iteration):
        cache=getattr(self,"_reference_feature_cache",{})
        if (self.cfg.clear.reuse_features and iteration==0
            and self.cfg.optim.clean_init=="current_tweedie"
            and self.cfg.local.structure_gate.enabled and level in cache):
            self.log["reused_canvas_windows"]=self.log.get("reused_canvas_windows",0)+len(set((v.r,v.c) for v in views))
            return fused_canvas_features(x,views,self.features.local,self.cfg,level,cached_features=cache[level])
        return super()._canvas_features(x,views,level,iteration)
    def _drift_step(self,*args,**kwargs):
        self._reference_feature_cache={}
        try:return super()._drift_step(*args,**kwargs)
        finally:
            self._reference_feature_cache={}
            self._candidate_detail_cache={}
    def run(self,prompt,seed=None):
        from .decode_rows import streamed_decode
        from .memory import offload_text_after_encoding
        with streamed_decode(self.cfg.clear.decode_chunk_rows,cpu_buffers=self.cfg.clear.decode_cpu_buffers,
                             fused_gpu=self.cfg.clear.decode_fused_gpu), offload_text_after_encoding(self.den,self.cfg.clear.offload_text_encoder):
            image=super().run(prompt,seed)
        self.log['decode_chunk_rows']=self.cfg.clear.decode_chunk_rows
        self.log['decode_cpu_buffers']=self.cfg.clear.decode_cpu_buffers
        self.log['decode_fused_gpu']=self.cfg.clear.decode_fused_gpu
        self.log['text_encoder_offloaded_after_encoding']=self.cfg.clear.offload_text_encoder
        self.log['proposal_backend']='clear'
        self.log['ntk_factor']=self.cfg.clear.ntk_factor
        self.log['ntk_mode']=self.cfg.clear.ntk_mode
        self.log['ntk_scope']='HR full Tweedie and CLEAR proposals; native LR and probes unchanged'
        self.log['clear_mask_cache']=dict(hits=self.clear_attention.cache_hits,misses=self.clear_attention.cache_misses,
                                        build_seconds=self.clear_attention.build_seconds)
        decode_stages(self,image)
        return image
