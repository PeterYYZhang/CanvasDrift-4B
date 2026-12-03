"""Opt-in RGB bridge: completed source -> decode -> resize -> encode -> one drift step.

The ordinary V4 pipeline continues to forbid VAE encode. This wrapper performs
one explicit encode between two independently audited phases.
"""
from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager
import argparse,copy,gc,json,time,types
import torch
import torch.nn.functional as F
import yaml
import flux2.autoencoder as ae_module
from flux2.sampling import get_schedule
from canvasdrift_common.denoiser import _fast_large_convolutions
from canvasdrift_common.latent_ops import consensus_step
from canvasdrift_common.canvas import down
from canvasdrift_common.tiling import View
from . import load_config
from .pipeline import CanvasDriftV4
from .reference import noise
from .global_drift import reference_features
from .logging_utils import Artifacts,timed
from .runtime import decode_with_policy

@dataclass
class RGBRefineConfig:
    source_config: str
    refine_config: str
    noise_t: float | None = None
    interpolation: str = 'bilinear'
    schedule: str = 'fixed'
    native_steps: int = 4

    def validate(self):
        if self.schedule not in ('fixed','native_last'):raise ValueError('Unknown refine schedule')
        if type(self.native_steps) is not int or self.native_steps<2:raise ValueError('native_steps must be an integer >= 2')
        if self.schedule=='fixed':
            if isinstance(self.noise_t,bool) or not isinstance(self.noise_t,(int,float)) or not 0<self.noise_t<1:
                raise ValueError('noise_t must be finite and in (0,1)')
        elif self.noise_t is not None:raise ValueError('native_last derives time from the native schedule; omit noise_t')
        if self.interpolation!='bilinear':raise ValueError('RGB bridge currently uses bilinear interpolation')
        return self

def load_rgb_refine_config(path,**overrides):
    path=Path(path).resolve();data=yaml.safe_load(path.read_text())
    if not isinstance(data,dict):raise ValueError('RGB refine YAML must be a mapping')
    allowed={'source_config','refine_config','noise_t','interpolation','schedule','native_steps'}
    if set(data)-allowed or set(overrides)-allowed:raise ValueError('Unknown RGB refine setting')
    data.update(overrides)
    for key in ('source_config','refine_config'):
        data[key]=str((path.parent/data[key]).resolve())
    return RGBRefineConfig(**data).validate()


def _encoder_forward_reuse(self,x):
    # The stock encoder stores all intermediate activations in hs, although it
    # only reads hs[-1]. Keep just the current tensor; identical module ordering.
    h=self.conv_in(x)
    for level in range(self.num_resolutions):
        for block in range(self.num_res_blocks):
            h=self.down[level].block[block](h)
            if len(self.down[level].attn)>0:h=self.down[level].attn[block](h)
        if level!=self.num_resolutions-1:h=self.down[level].downsample(h)
    h=self.mid.block_1(h);h=self.mid.attn_1(h);h=self.mid.block_2(h)
    h=self.norm_out(h);h=ae_module.swish(h);h=self.conv_out(h)
    return self.quant_conv(h).float()  # Packing and normalization stay fp32.

@torch.no_grad()
def encode_rgb(pipe,rgb,*,convolution_context=None):
    """One deterministic full-image encode, with temporary encoder memory reuse."""
    den=pipe.den;ae=den.ae;encoder=ae.encoder
    if pipe.device.type=='cuda':
        den.model.to('cpu')
        if hasattr(den,'text_encoder'):den.text_encoder.to('cpu')
        gc.collect();torch.cuda.empty_cache()
    old_forward=encoder.forward;old_swish=ae_module.swish
    encoder.forward=types.MethodType(_encoder_forward_reuse,encoder)
    if pipe.cfg.runtime.reuse_decode_buffer:
        ae_module.swish=lambda x:torch.sigmoid(x).mul_(x)
    try:
        context=_fast_large_convolutions if convolution_context is None else convolution_context
        with context(),torch.autocast(device_type=pipe.device.type,dtype=torch.bfloat16,enabled=pipe.device.type=='cuda'):
            latent=ae.encode(rgb[None].to(device=pipe.device,dtype=torch.float32))[0].float()
    finally:
        encoder.forward=old_forward;ae_module.swish=old_swish
    if not torch.isfinite(latent).all():raise RuntimeError('Non-finite RGB bridge encoding')
    return latent.detach()

@torch.no_grad()
def noisy_refine_state(clean,eta,t):
    if clean.shape!=eta.shape or not 0<t<1:raise ValueError('Invalid refine state or time')
    return ((1-t)*clean.float()+t*eta.float()).detach()

class RGBRefinePipeline:
    def __init__(self,settings,device='cuda',*,denoiser=None):
        self.settings=settings.validate();self.device=torch.device(device)
        self.source_cfg=load_config(settings.source_config);self.cfg=load_config(settings.refine_config)
        src,cfg=self.source_cfg,self.cfg
        if (src.output_size>=cfg.output_size or src.model_name!=cfg.model_name or src.progressive.enabled
            or cfg.progressive.enabled or cfg.hr_steps!=1 or cfg.local.limit!='none'
            or (cfg.global_.enabled and not src.reference.enabled)):
            raise ValueError('Requires a smaller fixed-resolution source, same model, one refine step, and a source LR reference for global drift')
        self.native_schedule=get_schedule(settings.native_steps,cfg.base_cfg.R**2) if settings.schedule=='native_last' else None
        self.refine_times=list(self.native_schedule[-2:]) if self.native_schedule is not None else [settings.noise_t,0.]
        self.source=CanvasDriftV4(src,self.device,denoiser=denoiser)
        self.source.retain_reference=True
        self.refine=CanvasDriftV4(cfg,self.device,denoiser=self.source.den)
        self.den=self.source.den;self.progress=None;self.log={}
        self.source_rgb=None;self.interpolated_rgb=None

    def _report(self,message):
        if self.progress:self.progress(message)

    def run(self,prompt,seed):
        if type(seed) is not int or seed<0:raise ValueError('seed must be nonnegative integer')
        self.source.progress=lambda m:self._report('SOURCE '+m)
        self.refine.progress=lambda m:self._report('REFINE '+m)
        self.log={'timings':[],'noise_t':self.refine_times[0],'schedule':self.settings.schedule,'native_schedule':self.native_schedule,'interpolation':self.settings.interpolation}
        with timed(self.log,'source_generation',self.device):rgb=self.source.run(prompt,seed)
        self.source_rgb=rgb.detach().cpu()
        source_log=copy.deepcopy(self.source.log)
        with torch.no_grad(),timed(self.log,'rgb_interpolation',self.device):
            up=F.interpolate(rgb[None],size=(self.cfg.output_size,self.cfg.output_size),mode=self.settings.interpolation,align_corners=False)[0]
            self.interpolated_rgb=up.detach().cpu()
            del rgb
        self._report(f'RGB bridge: {self.source_cfg.output_size} -> {self.cfg.output_size}; encode once')
        encode_calls=0;original_encode=self.den.ae.encode
        def counted_encode(*args,**kwargs):
            nonlocal encode_calls
            encode_calls+=1
            return original_encode(*args,**kwargs)
        self.den.ae.encode=counted_encode
        try:
            with timed(self.log,'vae_encode',self.device):clean=encode_rgb(self.refine,up)
        finally:self.den.ae.encode=original_encode
        del up
        if clean.shape!=(self.den.channels,self.cfg.base_cfg.side,self.cfg.base_cfg.side):raise RuntimeError('Unexpected encoded latent shape')
        pipe=self.refine;cfg=self.cfg;b=cfg.base_cfg;t,t_next=self.refine_times
        self.den.reset_counters();self.den.model.to(self.device)
        pipe.log={'version':'canvasdrift_v4_rgb_refine','config':cfg.to_dict(),'p_updates':False,'hr_view_predictions':0,
                  'view_counts':{},'model_times':{},'iterations':[],'global_backwards':0,'hr_time_steps':1,'hr_schedule':list(self.refine_times)}
        with torch.no_grad():
            # Source prompt embedding remains cached; text encoder need not reload.
            emb=self.den.encode_prompt(prompt)
            pipe._candidate_prompts={0:self.den.encode_prompt('')} if cfg.finest_candidate_prompt=='empty' else None
            pipe.features.start_run(emb,noise(self.den,seed,'feature_probe',b.side))
            anchor=None
            if cfg.anchor.enabled:
                a=(pipe.ops.down_state(clean,b.L) if cfg.anchor.op=='smooth' else down(clean,b.L)).detach()
                fa=pipe.features.local.for_views(a[None],b.L,[View(b.L,0,0,0)])[0].detach();anchor=(a,fa)
            ref=reference_features(self.source.reference_latent,pipe.features,cfg) if cfg.global_.enabled else None
            z=noisy_refine_state(clean,noise(self.den,seed,'rgb_refine_noise',b.side),t)
        artifacts=Artifacts(cfg,f'rgb_refine_seed{seed}')
        self._report(f'One 4K refine time step: {t:.6f} -> 0')
        with timed(self.log,'refine_step',self.device):
            clean=pipe._drift_step(z,clean,t,self.source_cfg.hr_steps,emb,seed,anchor,ref,cfg.anchor.beta[-1],cfg.scales.alpha_fine[-1],artifacts)
            final=consensus_step(z,clean,t,t_next)
        with timed(self.log,'final_decode',self.device):result=decode_with_policy(pipe,final)
        expected_global=cfg.optim.inner_iters if cfg.global_.enabled else 0
        if encode_calls!=1 or self.den.decode_calls!=1 or self.den.velocity_view_predictions!=pipe.log['hr_view_predictions'] or pipe.log['global_backwards']!=expected_global:
            raise RuntimeError('RGB refine counter mismatch')
        self.log.update(source=source_log,refine=pipe.log,vae_encode_calls=encode_calls,
                        total_decode_calls=source_log['decode_calls']+self.den.decode_calls,
                        refine_time_steps=1,refine_feature_forward_calls=pipe.features.forward_calls)
        return result

def main(argv=None):
    from .run import configure_device,json_safe
    from canvasdrift_common.io import save_image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--prompt',required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--noise-t',type=float);p.add_argument('--device',default='cuda');p.add_argument('--out',required=True)
    p.add_argument('--schedule',choices=['fixed','native_last']);p.add_argument('--native-steps',type=int)
    args=p.parse_args(argv);overrides={}
    if args.schedule is not None:overrides.update(schedule=args.schedule,noise_t=None)
    if args.noise_t is not None:
        if args.schedule=='native_last':p.error('--noise-t cannot be combined with --schedule native_last')
        overrides.update(schedule='fixed',noise_t=args.noise_t)
    if args.native_steps is not None:overrides['native_steps']=args.native_steps
    settings=load_rgb_refine_config(args.config,**overrides)
    cfg=load_config(settings.refine_config);device=configure_device(args.device,cfg.runtime.memory_limit_gib)
    pipe=RGBRefinePipeline(settings,device);pipe.progress=print
    started=time.perf_counter();rgb=pipe.run(args.prompt,args.seed)
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True);save_image(rgb,path,cfg.base_cfg.output.preview_res)
    path.with_suffix('.json').write_text(json.dumps(json_safe({'seconds':time.perf_counter()-started,'log':pipe.log}),indent=2))
    print(f'Saved {path}')

if __name__=='__main__':main()
