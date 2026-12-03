"""Same final FLUX sampler on a fixed width:height ratio at every scale.

Only shape construction and rectangular probe binding differ. The existing
bottom-up predictor, admission/repair and cross-scale updater run unchanged.
No square padding, image crop, post-generation resize or new schedule shift.
"""
import math
import torch
from canvasdrift_common.latent_ops import split_flow_state,resize_clean_latent,lift_noise,noise_down,resample_weights
from canvasdrift_common.seeds import derive_gen
from canvasdriftv4.progressive import stage_config,progressive_schedule,lift_consensus,noise_coefficients
from canvasdriftv4.scale_ops import ScaleOperators
from canvasdriftv4.runtime import decode_with_policy
from canvasdriftv4_clear.decode_rows import streamed_decode
from canvasdriftv4_clear.memory import offload_text_after_encoding
from .multiscale import MultiscaleClearPipeline


def shape_for(cfg,height):
    aw,ah=cfg.aspect_ratio
    if height*aw%ah or height%16 or (height*aw//ah)%16:
        raise ValueError('Aspect ratio must produce complete packed tokens')
    return height//16,(height*aw//ah)//16


class RectangularClearPipeline(MultiscaleClearPipeline):
    @torch.no_grad()
    def run(self,prompt,seed=None):
        cfg=self.cfg;seed=cfg.base_cfg.seed if seed is None else seed
        if type(seed) is not int or seed<0:raise ValueError('Nonnegative integer seed required')
        self.den.model.to(self.device)
        if hasattr(self.den,'text_encoder'):self.den.text_encoder.to(self.device)
        self.den.reset_counters();self._scale_trajectories.clear()
        self._multiscale_next=None;self._candidate_prompts=None
        original_encode=self.den.ae.encode
        def forbidden(*a,**kw):raise RuntimeError('Packed rectangular generation must not VAE encode')
        self.den.ae.encode=forbidden
        try:
            with streamed_decode(cfg.clear.decode_chunk_rows,cpu_buffers=cfg.clear.decode_cpu_buffers,
                                 fused_gpu=cfg.clear.decode_fused_gpu),offload_text_after_encoding(self.den,cfg.clear.offload_text_encoder):
                result=self._run_rectangle(prompt,seed)
            return result
        finally:
            self.den.ae.encode=original_encode;self.cfg=cfg
            self.features.cfg=cfg;self.ops=ScaleOperators(self.den.ae,cfg.scale_ops)
            self._multiscale_times=None;self._multiscale_next=None;self._scale_trajectories.clear()

    def _run_rectangle(self,prompt,seed):
        from flux2.sampling import get_schedule
        cfg=self.cfg;b=cfg.base_cfg;pg=cfg.progressive
        sizes=pg.stage_sizes or [pg.mid_size]*pg.mid_steps+[cfg.output_size]*cfg.hr_steps
        initial=cfg.clear.initial_size or b.base_res
        full_shape=shape_for(cfg,cfg.output_size)
        def noise(tag,height):
            # Match the batch's original plain-seed LR convention. Other fields
            # retain the shared explicit seed/tag derivation.
            gen=(torch.Generator(device=self.device).manual_seed(seed) if tag=='lr_noise'
                 else derive_gen(seed,'v2',tag,device=self.device))
            return torch.randn((self.den.channels,*shape_for(cfg,height)),device=self.device,dtype=torch.float32,generator=gen)
        self.log=dict(version='canvasdriftv4_clear_notweedie',config=cfg.to_dict(),
            aspect_ratio=list(cfg.aspect_ratio),output_shape=[cfg.output_size,cfg.output_size*cfg.aspect_ratio[0]//cfg.aspect_ratio[1]],
            p_updates=False,hr_view_predictions=0,view_counts={},model_times={},iterations=[],
            global_backwards=0,global_reference_velocity_evals=0,vae_encode_calls=0,
            hr_time_steps=0,mid_time_steps=0,canvas_time_steps=0,resolution_steps=[],
            ntk_mode=cfg.clear.ntk_mode,ntk_factor=cfg.clear.ntk_factor)
        probe_noise=noise('feature_probe',cfg.output_size)
        emb=self.den.encode_prompt(prompt);eta=noise('handoff_noise',cfg.output_size)
        native=list(getattr(self.den,'native_schedule',get_schedule)(cfg.reference.lr_full_steps,b.R**2))
        native[0],native[-1]=1.,0.
        times=progressive_schedule(native,cfg,len(sizes));self._multiscale_times=times
        self.log.update(native_schedule=native,canvas_schedule=times,
                        sampling_schedule=dict(size=b.base_res,image_seq_len=b.R**2,steps=cfg.reference.lr_full_steps,source='flux2.get_schedule'))
        low=noise('lr_noise',initial)
        self._report(f'Initial prefix {low.shape[-1]*16}x{low.shape[-2]*16}; native square schedule unchanged')
        velocity=(self._initial_full_velocity(low[None],native[0],emb) if cfg.multiscale_prediction.initial_full_attention
                  else self._initial_local_velocity(low[None],native[0],emb))[0].float()
        low=low+(native[1]-native[0])*velocity
        clean,residual=split_flow_state(low,native[1],velocity)
        self._scale_trajectories.seed_lr(low,clean,native[1])
        self.log['lr_trajectory_seed']=dict(packed_shape=list(low.shape[-2:]),packed_side=max(low.shape[-2:]),t=native[1],source='actual_lr_noisy_endpoint_before_lifting')
        self.log['lr_velocity_evals']=self.den.velocity_view_predictions
        first=sizes[0];factor=first//initial
        c=resize_clean_latent(clean,factor,self.den.ae,mode=b.signal_lift).float()
        eta_mid=noise_coefficients(eta,cfg.output_size//first,b.noise_lift)
        z=(1-native[1])*c+native[1]*lift_noise(residual,eta_mid,factor,space=b.noise_lift)
        self.features.start_run(emb,probe_noise)
        fine=resample_weights(cfg.scales.alpha_fine,len(sizes))
        for h,(height,t,tn) in enumerate(zip(sizes,times,times[1:])):
            if h and height!=sizes[h-1]:
                with torch.no_grad():
                    transition_eta=noise_coefficients(eta,cfg.output_size//height,b.noise_lift)
                    z,c=lift_consensus(z,c,t,transition_eta,self.den.ae,signal_mode=b.signal_lift,noise_space=b.noise_lift)
                self.log.setdefault('resolution_lifts',[]).append(dict(from_size=sizes[h-1],to_size=height,t=t,noise_seed_tag='handoff_noise'))
            stage=stage_config(cfg,height,max(0,h-pg.mid_steps))
            self.cfg=stage;self.features.cfg=stage;self.ops=ScaleOperators(self.den.ae,stage.scale_ops)
            shift=int(math.log2(cfg.output_size//height))
            for probe in (self.features.local,self.features.global_probe):
                probe._noise_levels={l:noise_down(probe_noise,shift+l) for l in range(stage.base_cfg.L+1)}
            self._report(f'Canvas {h+1}/{len(sizes)} {z.shape[-1]*16}x{z.shape[-2]*16}: {t:.6f}->{tn:.6f}')
            c=self._drift_step(z,c,t,h,emb,seed,None,None,0.,fine[h],None)
            z=self._advance_state(z,c,t,tn)
            self.log['mid_time_steps' if h<pg.mid_steps else 'hr_time_steps']+=1
            self.log['canvas_time_steps']+=1
            self.log['resolution_steps'].append(dict(size=height,shape=[height,height*cfg.aspect_ratio[0]//cfg.aspect_ratio[1]],t=t,t_next=tn,levels=stage.proposal_level_count()))
        self.cfg=cfg
        if z.shape[-2:]!=full_shape:raise RuntimeError('Final latent shape mismatch')
        result=decode_with_policy(self,z)
        self.log.update(decode_calls=self.den.decode_calls,feature_forward_calls=self.features.forward_calls,
            local_drift_enabled=False,update_mode='cross_scale',independent_multiscale_prediction=True,
            decode_chunk_rows=cfg.clear.decode_chunk_rows,decode_fused_gpu=cfg.clear.decode_fused_gpu,
            ntk_scope='spatial I-Max at actual proposal shape; feature probes native',
            proposal_backend='clear',clear_mask_cache=dict(hits=self.clear_attention.cache_hits,misses=self.clear_attention.cache_misses))
        expected=sum(row['levels'] for row in self.log['resolution_steps'])
        if self.log['lr_velocity_evals']!=1 or self.log['hr_view_predictions']!=expected or self.den.velocity_view_predictions!=1+expected or self.den.decode_calls!=1:
            raise RuntimeError('Rectangular inference counter mismatch')
        if result.shape!=(3,cfg.output_size,cfg.output_size*cfg.aspect_ratio[0]//cfg.aspect_ratio[1]) or not torch.isfinite(result).all():
            raise RuntimeError('Invalid rectangular decode')
        return result
