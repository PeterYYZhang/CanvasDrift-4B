"""Standalone V4 CLI; all method choices are represented in saved YAML."""
import argparse,json,time
from pathlib import Path
import torch
import yaml
from canvasdrift_common.io import save_image,json_safe
from . import load_config,make_pipeline

def parse_args(argv=None):
    p=argparse.ArgumentParser(description='CanvasDrift V4: no-P dual drift for FLUX.2 Klein')
    p.add_argument('--model',choices=['flux.2-klein-4b','flux.2-klein-9b'])
    p.add_argument('--finest-candidate-prompt',choices=['full','empty'])
    p.add_argument('--config',default=None);p.add_argument('--prompt',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--out',default=None);p.add_argument('--device',default='cuda')
    for flag in ('global','reference','repulsion','mu'):p.add_argument('--no-'+flag,action='store_true')
    p.add_argument('--scale-ops',choices=['smooth','box']);p.add_argument('--local-limit',choices=['none','multidiffusion','texture_opt'])
    p.add_argument('--local-temps',help='Comma-separated positive temperatures, e.g. 0.1,0.3,1.0')
    p.add_argument('--stage-sizes',help='Post-LR resolutions, one step each, e.g. 2048,3072,4096; sets hr_steps=1')
    p.add_argument('--mid-size',type=int,help='Enable progressive generation at this intermediate pixel size')
    p.add_argument('--mid-steps',type=int,help='Number of intermediate canvas time steps')
    p.add_argument('--eta',type=float);p.add_argument('--inner-iters',type=int)
    p.add_argument('--chunk-rows',type=int);p.add_argument('--batch-size',type=int)
    p.add_argument('--memory-limit-gib',type=float)
    return p.parse_args(argv)

def configure_device(name,memory_limit_gib):
    device=torch.device(name)
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA is not available')
        index=torch.cuda.current_device() if device.index is None else device.index
        device=torch.device('cuda',index)
        if memory_limit_gib is not None:
            total=torch.cuda.get_device_properties(device).total_memory
            fraction=memory_limit_gib*1024**3/total
            if fraction>1:raise ValueError('Memory limit exceeds GPU capacity')
            torch.cuda.set_per_process_memory_fraction(fraction,device)
    return device

def main(argv=None):
    args=parse_args(argv)
    overrides={k:v for k,v in {'model_name':args.model,'finest_candidate_prompt':args.finest_candidate_prompt,'scale_ops.mode':args.scale_ops,'local.limit':args.local_limit,
                'local.temps':[float(v) for v in args.local_temps.split(',')] if args.local_temps else None,
                'progressive.enabled':True if args.mid_size is not None or args.stage_sizes else None,
                'progressive.stage_sizes':[int(v) for v in args.stage_sizes.split(',')] if args.stage_sizes else None,
                'hr_steps':1 if args.stage_sizes else None,
                'progressive.mid_size':args.mid_size,'progressive.mid_steps':args.mid_steps,
                'optim.eta':args.eta,'optim.inner_iters':args.inner_iters,'local.chunk_rows':args.chunk_rows,
                'base_overrides.batch_size':args.batch_size,'runtime.memory_limit_gib':args.memory_limit_gib}.items() if v is not None}
    for flag,key in ((args.no_global,'global.enabled'),(args.no_reference,'reference.enabled'),
                     (args.no_repulsion,'local.repulsion'),(args.no_mu,'global.mu.enabled')):
        if flag:overrides[key]=False
    cfg=load_config(args.config,**overrides)
    path=Path(args.out) if args.out else Path(cfg.logging.out_dir)/f'canvasdriftv4_seed{args.seed}.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    cfg.logging.out_dir=str(path.parent)
    config=cfg.to_dict();resolved=config.pop('resolved_base')
    path.with_suffix('.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    print('Effective V4 configuration:\n'+yaml.safe_dump(config,sort_keys=False),flush=True)
    device=configure_device(args.device,cfg.runtime.memory_limit_gib)
    pipe=make_pipeline(cfg,device);pipe.artifact_prefix=path.stem
    pipe.progress=lambda message:print(message,flush=True)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    started=time.perf_counter();image=pipe.run(args.prompt,args.seed)
    save_image(image,path,cfg.base_cfg.output.preview_res)
    record={'prompt':args.prompt,'seed':args.seed,'seconds':time.perf_counter()-started,
            'config':cfg.to_dict(),'log':pipe.log,'shape':list(image.shape),
            'peak_gpu_gb':torch.cuda.max_memory_allocated(device)/1e9 if device.type=='cuda' else 0}
    path.with_suffix('.json').write_text(json.dumps(json_safe(record),indent=2,allow_nan=False)+'\n')
    print(f'Saved {path}; {record["seconds"]:.1f}s; LR={pipe.log["lr_velocity_evals"]}, HR={pipe.log["hr_time_steps"]}, decode={pipe.log["decode_calls"]}',flush=True)

if __name__=='__main__':main()
