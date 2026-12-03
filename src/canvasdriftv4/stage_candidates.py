"""Stage candidates, with an optional Tweedie-derived whole-image coarse view."""
import time
import torch
import torch.nn.functional as F
from canvasdrift_common.seeds import derive_gen
from canvasdrift_common.tiling import make_views,View
from canvasdrift_common.canvas import crop_views

@torch.no_grad()
def predict_stage_candidates(pipe,z,t,h,prompt,seed):
    cfg=pipe.cfg;b=cfg.base_cfg;views={};candidates={};features={}
    for level in range(b.L+1):
        factor=cfg.scale_factor(level)
        gen=derive_gen(seed,'v2','shift',h,level,device=pipe.device)
        if level==b.L:
            vlist=[View(level,0,0,0)]
        elif b.zoom==2 and cfg.output_size==cfg.progressive.mid_size and cfg.progressive.mid_window_layout=='fixed_grid':
            # 0, R/2, R on each axis: nine windows, full patch coverage.
            vlist=make_views(level,b.zoom,b.R,b.latent_cell,None)
        else:vlist=make_views(level,b.zoom,b.R,b.latent_cell,gen)
        reuse_tweedie=level==b.L and cfg.local.coarse_candidate_source=='current_tweedie'
        amplitude=1-t+t/factor;model_t=t/(factor*amplitude)
        embedding=(getattr(pipe,'_candidate_prompts',None) or {}).get(level,prompt)
        if pipe.device.type=='cuda':torch.cuda.synchronize(pipe.device)
        start=time.perf_counter();chunks=[]
        if reuse_tweedie:
            reference=getattr(pipe,'_current_tweedie',None)
            if reference is None or reference.shape!=z.shape:
                raise RuntimeError("Coarse Tweedie candidate requires this step's full-resolution clean prediction")
            # Already clean: use the same physical reduction as the drift query.
            # No box-noise correction and no second velocity prediction.
            clean=pipe.ops.down_state(reference.float(),level)[None].detach()
            if clean.shape[-2:]!=(b.R,b.R):
                raise RuntimeError('Coarse Tweedie view must match the native window')
            predictions=0;candidate_time=t
            pipe.log.setdefault('coarse_tweedie_candidates',[]).append(dict(
                step=h,level=level,source_step=h,source_t=float(t),source_size=cfg.output_size,
                packed_side=b.R,frozen=True,extra_velocity_predictions=0))
            pipe._report(f'  level {level}: whole-image candidate from current Tweedie; no extra velocity prediction')
        else:
            x=(z if factor==1 else F.avg_pool2d(z[None],factor)[0])/amplitude
            pipe._report(f'  level {level}: {len(vlist)} native windows, canvas {x.shape[-1]*16}px, model t={model_t:.6f}')
            cache=None
            if cfg.candidate_global_kv.enabled:
                from .global_kv import prepare_global_cache,predict_with_global_kv
                cache=prepare_global_cache(pipe,prompt,h,level)
            for i in range(0,len(vlist),b.batch_size):
                crops=crop_views(x,vlist[i:i+b.batch_size],b.R)
                velocity=(pipe.den.predict_velocity(crops,model_t,embedding) if cache is None else
                          predict_with_global_kv(pipe,crops,model_t,embedding,vlist[i:i+b.batch_size],cache))
                chunks.append(crops-model_t*velocity.float())
            del cache
            clean=torch.cat(chunks).detach()
            predictions=len(vlist);candidate_time=model_t
        if pipe.device.type=='cuda':torch.cuda.synchronize(pipe.device)
        pipe.log.setdefault('context_predictions',[]).append(dict(step=h,level=level,core_views=len(vlist),context_side_packed=b.R,context_size_pixels=b.base_res,unique_predictions=predictions,source='current_tweedie' if reuse_tweedie else 'noisy_view',seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(pipe.device) if pipe.device.type=='cuda' else None))
        pipe.log['hr_context_predictions']=pipe.log.get('hr_context_predictions',0)+predictions
        pipe.log['hr_view_predictions']+=predictions
        pipe.log['view_counts'][h,level]=len(vlist);pipe.log['model_times'][h,level]=candidate_time
        views[level]=vlist;candidates[level]=clean;features[level]=pipe.features.local.for_views(clean,level,vlist).detach()
    return views,candidates,features
