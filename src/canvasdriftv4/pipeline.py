"""Continuous FLUX sampling driven by latent displacement; no P update path."""
from types import SimpleNamespace
from copy import copy
from dataclasses import replace
import torch
from canvasdrift_common.denoiser import FluxDenoiser
from canvasdrift_common.candidates import predict_candidates
from canvasdrift_common.latent_ops import hr_schedule,consensus_step,resample_weights
from canvasdrift_common.canvas import down
from canvasdrift_common.tiling import View
from .reference import handoff_and_reference,noise
from .features import Features,fused_canvas_features
from .local_drift import build_slots,local_latent_drift
from .structure_gate import filter_banks,mask_combined_update,taper_local_update
from .scale_ops import ScaleOperators
from .combine import combine_scales
from .global_drift import reference_features,global_gradient,GlobalBudget,needs_global_features
from .logging_utils import timed,Artifacts
from .runtime import decode_with_policy

class CanvasDriftV4:
    def __init__(self,cfg,device='cuda',*,denoiser=None):
        self.cfg=cfg.resolve(); self.device=torch.device(device)
        if cfg.anchor.enabled and cfg.anchor.source=='previous_tweedie' and not cfg.progressive.enabled:
            raise ValueError('previous_tweedie anchor requires the progressive pipeline')
        if cfg.global_.input_resolution=='full' and not cfg.progressive.enabled:
            raise ValueError('Full-resolution global features require the progressive current_full pipeline')
        if cfg.local.structure_gate.enabled and not cfg.progressive.enabled:
            raise ValueError('structure gate requires the progressive current_full pipeline')
        if cfg.local.coarse_candidate_source=='current_tweedie' and not cfg.progressive.enabled:
            raise ValueError('current_tweedie coarse candidate requires the progressive pipeline')
        if cfg.candidate_global_kv.enabled and not cfg.progressive.enabled:
            raise ValueError('candidate_global_kv requires the progressive pipeline')
        if cfg.optim.clean_init=='current_tweedie' and not cfg.progressive.enabled:
            raise ValueError('current_tweedie clean_init requires the progressive pipeline')
        self.den=denoiser or FluxDenoiser(cfg.base_cfg,self.device,model_name=cfg.model_name)
        self.features=Features(self.den,cfg)
        self.ops=ScaleOperators(self.den.ae,cfg.scale_ops)
        self.progress=None;self.log={}
    def _report(self,message):
        if self.progress:self.progress(message)
    def _candidates(self,z,t,h,prompt,seed):
        # Shared candidate-only routine; no historical optimizer dependency.
        base=self.cfg.base_cfg
        if self.cfg.candidate_global_kv.enabled or self.cfg.local.coarse_candidate_source=='current_tweedie' or base.zoom==3 or (base.zoom==2 and self.cfg.output_size==self.cfg.progressive.mid_size
                            and self.cfg.progressive.mid_window_layout=='fixed_grid'):
            from .stage_candidates import predict_stage_candidates
            return predict_stage_candidates(self,z,t,h,prompt,seed)
        class CandidateConfig:
            L=0 if self.cfg.local.limit!='none' else base.L
            def __getattr__(self,name):return getattr(base,name)
        adapter=SimpleNamespace(cfg=CandidateConfig(),den=self.den,feat=self.features.local,
                                device=self.device,log=self.log,_report=self._report)
        kwargs = {}
        if getattr(self,'_candidate_prompts',None):
            kwargs['prompt_by_level'] = self._candidate_prompts
        views,candidates,features=predict_candidates(adapter,z,t,h,prompt,seed,**kwargs)
        # Candidate probes remain required even if inherited V3 P/F flags are off.
        with torch.no_grad():
            for l in views:
                if l not in features:features[l]=self.features.local.for_views(candidates[l],l,views[l]).detach()
        return views,candidates,features
    def run(self,prompt,seed=None):
        seed=self.cfg.base_cfg.seed if seed is None else seed
        if type(seed) is not int or seed<0:raise ValueError('seed must be a nonnegative integer')
        # A pipeline may be reused after a previous decode offloaded its backbone.
        self.den.model.to(self.device)
        if hasattr(self.den,'text_encoder'):self.den.text_encoder.to(self.device)
        encode=self.den.ae.encode;encode_calls=0
        expected_encodes,expected_decodes=getattr(self,'_vae_call_budget',lambda:(0,1))()
        def forbidden_encode(*args,**kwargs):
            nonlocal encode_calls
            encode_calls+=1
            if not expected_encodes:raise RuntimeError('V4 must never call VAE encode')
            if encode_calls>expected_encodes:raise RuntimeError('Exceeded configured RGB lifting encode count')
            return encode(*args,**kwargs)
        self.den.ae.encode=forbidden_encode
        try:
            result=self._run(prompt,seed)
        finally:
            self.den.ae.encode=encode
        self.log['vae_encode_calls']=encode_calls
        expected_lr=self.cfg.reference.lr_full_steps if self.cfg.reference.enabled else self.cfg.lr_steps
        expected_lr+=getattr(self,'_additional_lr_predictions',lambda:0)()
        if self.cfg.progressive.enabled:
            from .progressive import stage_config
            pg=self.cfg.progressive
            sizes=pg.stage_sizes or [pg.mid_size]*pg.mid_steps+[self.cfg.output_size]*self.cfg.hr_steps
            mid_count=len(sizes)-self.cfg.hr_steps
            active_steps=sum(needs_global_features(stage_config(self.cfg,size,max(0,h-mid_count)))
                             for h,size in enumerate(sizes))
        else:
            active_steps=self.cfg.hr_steps*int(needs_global_features(self.cfg))
        expected_global=active_steps*self.cfg.optim.inner_iters
        if (self.log['lr_velocity_evals']!=expected_lr or self.log['decode_calls']!=expected_decodes or encode_calls!=expected_encodes
            or self.log['global_backwards']!=expected_global
            or self.den.velocity_view_predictions!=expected_lr+self.log['hr_view_predictions']+self.log.get('global_reference_velocity_evals',0)):
            raise RuntimeError('V4 inference counter mismatch')
        return result

    def _run(self,prompt,seed=None):
        if self.cfg.progressive.enabled:
            from .progressive import run_progressive
            return run_progressive(self,prompt,seed)
        cfg=self.cfg;b=cfg.base_cfg;seed=b.seed if seed is None else seed
        self.den.reset_counters()
        artifacts=Artifacts(cfg,getattr(self,'artifact_prefix',f'canvasdriftv4_seed{seed}'))
        self.log={'version':cfg.version,'config':cfg.to_dict(),'p_updates':False,'hr_view_predictions':0,'view_counts':{},'model_times':{},
                  'hr_time_steps':0,'iterations':[],'vae_encode_calls':0,'global_backwards':0}
        with torch.no_grad():
            emb=self.den.encode_prompt(prompt)
            # Empty conditioning affects only finest-scale candidate velocities.
            # LR/reference and all local/global probes retain the full prompt.
            self._candidate_prompts = ({0:self.den.encode_prompt('')}
                                       if cfg.finest_candidate_prompt == 'empty' else None)
            self.log['candidate_prompt_by_level'] = {
                l:cfg.finest_candidate_prompt if l==0 else 'full' for l in range(b.L+1)}
            self._report('Candidate prompts: '+str(self.log['candidate_prompt_by_level']))
            z,c,reference,native=handoff_and_reference(self.den,cfg,emb,seed)
            if getattr(self,'retain_reference',False):
                self.reference_latent=reference
            self.log['lr_velocity_evals']=self.den.velocity_view_predictions
            self.features.start_run(emb,noise(self.den,seed,'feature_probe',b.side))
            anchor=None
            if cfg.anchor.enabled:
                a=(self.ops.down_state(c,b.L) if cfg.anchor.op=='smooth' else down(c,b.L)).detach()
                fa=self.features.local.for_views(a[None],b.L,[View(b.L,0,0,0)])[0].detach()
                anchor=(a,fa)
            ref=reference_features(reference,self.features,cfg) if needs_global_features(cfg) else None
        betas=resample_weights(cfg.anchor.beta,cfg.hr_steps)
        fine_weights=resample_weights(cfg.scales.alpha_fine,cfg.hr_steps)
        times=hr_schedule(native,cfg.lr_steps,cfg.hr_steps);self.log['hr_schedule']=times
        self.log['native_schedule']=native
        for h,(t,t_next) in enumerate(zip(times,times[1:])):
            self._report(f'HR {h+1}/{cfg.hr_steps}: {t:.6f} -> {t_next:.6f}')
            c=self._drift_step(z,c,t,h,emb,seed,anchor,ref,betas[h],fine_weights[h],artifacts)
            z=consensus_step(z,c,t,t_next);self.log['hr_time_steps']+=1
        with timed(self.log,'vae_decode',self.device):
            result=decode_with_policy(self,z)
        self.log['decode_calls']=self.den.decode_calls
        self.log['feature_forward_calls']=self.features.forward_calls
        self.log['local_feature_forward_calls']=self.features.local.forward_calls
        self.log['global_feature_forward_calls']=self.features.global_probe.forward_calls
        return result

    def _filter_banks(self,banks,reference,cfg):
        return filter_banks(banks,reference,self.ops,self.features.local,cfg)

    def _local_drift(self,x,bank,phi,normalizers=None):
        return local_latent_drift(x,bank,phi,self.cfg,normalizers=normalizers)

    def _canvas_features(self,x,views,level,iteration):
        return fused_canvas_features(x,views,self.features.local,self.cfg,level)

    def _drift_step(self,z,c,t,h,emb,seed,anchor,ref,beta,fine_weight,artifacts):
        cfg=self.cfg;b=cfg.base_cfg
        with timed(self.log,'candidate_prediction',self.device,hr=h):
            views,candidates,features=self._candidates(z,t,h,emb,seed)
        initialize=getattr(self,'_initialize_from_candidates',None)
        if initialize is not None:c=initialize(c,h)
        levels=[0] if cfg.local.limit!='none' else list(range(b.L+1))
        banks={l:build_slots(views[l],candidates[l],features[l],b.side//cfg.scale_factor(l),cfg,
                             anchor=(*anchor,beta) if anchor is not None and l==b.L else None) for l in levels}
        gate_cfg=cfg
        if h<cfg.local.structure_gate.detail_start_step:
            gate_cfg=copy(cfg)
            gate_cfg.local=replace(cfg.local,structure_gate=replace(
                cfg.local.structure_gate,detail_pool=None,update_taper_tokens=0))
        if cfg.local.structure_gate.enabled:
            reference=getattr(self,'_structure_reference',None)
            if reference is None:raise RuntimeError('Missing current-step Tweedie structure reference')
            with timed(self.log,'structure_filter',self.device,hr=h):
                gate_stats=self._filter_banks(banks,reference,gate_cfg)
            self.log.setdefault('structure_filter',[]).append({'hr':h,'levels':gate_stats,'reference':getattr(self,'_structure_reference_source',None) or 'current_full_tweedie'})
            self._report('  structure filter: '+str({l:round(s['paused_fraction'],3) for l,s in gate_stats.items()}))
        self.log.setdefault('global_compute',[]).append(dict(
            hr=h,enabled=bool(ref is not None and needs_global_features(cfg)),
            budget_ratio=cfg.global_.budget_ratio,mu_enabled=cfg.global_.mu.enabled))
        phis={}; normalizers={};budget=None
        for k in range(cfg.optim.inner_iters):
            with torch.no_grad(),timed(self.log,'canvas_features',self.device,hr=h,iteration=k):
                xs={l:self.ops.down_state(c,l) for l in levels}
                refresh=k%cfg.optim.refresh_every==0
                if refresh:
                    phis={l:self._canvas_features(xs[l],views[l],l,k) for l in levels}
                    normalizers={}
            with timed(self.log,'global_forward_backward',self.device,hr=h,iteration=k):
                if ref is not None and needs_global_features(cfg):
                    grad,mus,global_stats=global_gradient(c,ref,self.features,self.ops,cfg)
                    self.log['global_backwards']+=1
                    mu=mus[0]
                else:
                    grad=torch.zeros_like(c);mu=torch.zeros(c.shape[-2:],device=c.device,dtype=torch.float32)
                    global_stats={'v_norm_mean':0.,'v_norm_q90':0.,'v_norm_max':0.,'mu_mean':0.,'mu_max':0.,'mu_area_above_half':0.,'loss':0.,'gradient_norm':0.}
            with timed(self.log,'local_drift',self.device,hr=h,iteration=k):
                dx={};stats={}
                for l in levels:
                    dx[l],stats[l]=self._local_drift(xs[l],banks[l],phis[l],normalizers=normalizers.get(l))
                    normalizers[l]=(stats[l].get('m_lat',1),stats[l].get('m_feat',1))
                    if cfg.local.structure_gate.enabled:
                        dx[l]=taper_local_update(dx[l],banks[l],gate_cfg.local.structure_gate.update_taper_tokens)
            with timed(self.log,'combine_update',self.device,hr=h,iteration=k):
                combine_options=({'support':{l:banks[l].prior_sum>0 for l in levels}}
                                 if cfg.local.structure_gate.enabled else {})
                delta,gammas=combine_scales(dx,[fine_weight]+cfg.scales.alpha_coarse,mu,self.ops,cfg.global_.mu.kappa,**combine_options)
                if cfg.local.structure_gate.enabled:
                    delta=mask_combined_update(delta,banks)
                local_step=cfg.optim.eta*delta
                if k==0:budget=GlobalBudget(float(local_step.norm()),cfg)
                global_step,budget_stats=budget.apply(grad)
                c=(c+local_step+global_step).detach()
                if not torch.isfinite(c).all():raise RuntimeError('Non-finite V4 canvas')
            row={'hr':h,'iteration':k,'local':stats,'global':global_stats,**budget_stats,
                 'scale_displacement_norms':{l:float(d.norm()) for l,d in dx.items()},'gammas':gammas,
                 'local_step_norm':float(local_step.norm()),
                 'timings':[t for t in self.log.get('timings',[]) if t.get('hr')==h and t.get('iteration')==k],
                 'peak_allocated_bytes':torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else 0}
            self.log['iterations'].append(row);artifacts.iteration(row)
            self._report(f'  dual drift {k+1}/{cfg.optim.inner_iters}: local {row["local_step_norm"]:.4g}, global {row["global_step_norm"]:.4g}, mu {global_stats["mu_mean"]:.3g}')
        if ref is not None and needs_global_features(cfg) and cfg.global_.mu.enabled:
            self.log.setdefault('mu_previews',[]).append(artifacts.mu(mu,h))
        return c
