"""Optional clean-stage checkpoints; diagnostic RGB decode only after sampling."""
from pathlib import Path
import time,json
import torch
from canvasdrift_common.io import save_image
from canvasdriftv4.runtime import decode_with_policy


def record_stage(pipe,name,clean,*,t,t_next,state=None,velocity=None):
    if not pipe.save_stages:return
    start=time.perf_counter()
    prefix=getattr(pipe,'artifact_prefix','clear_stages')
    root=Path(pipe.cfg.logging.out_dir)/(prefix+'_steps');root.mkdir(parents=True,exist_ok=True)
    path=root/(name+'.pt')
    payload={'clean':clean.detach().float().cpu().clone(),'t':float(t),
             't_next':None if t_next is None else float(t_next)}
    if state is not None:payload['state_after']=state.detach().float().cpu().clone()
    if velocity is not None:payload['effective_velocity']=velocity.detach().float().cpu().clone()
    torch.save(payload,path)
    pipe.log.setdefault('stage_outputs',[]).append({'name':name,'latent':str(path),
        'pixel_size':clean.shape[-1]*16,'t':float(t),'t_next':payload['t_next'],
        'checkpoint_seconds':time.perf_counter()-start})


@torch.no_grad()
def decode_stages(pipe,final_rgb):
    if not pipe.save_stages:return
    rows=pipe.log.get('stage_outputs',[])
    start=time.perf_counter();before=pipe.den.decode_calls
    pipe.log['sampling_decode_calls']=before
    for row in rows:
        path=Path(row['latent']).with_suffix('.png')
        if row['t_next']==0:
            rgb=final_rgb
        else:
            pipe._report('Diagnostic decode after sampling: '+row['name'])
            payload=torch.load(row['latent'],map_location='cpu',weights_only=True)
            rgb=decode_with_policy(pipe,payload['clean'].to(pipe.device))
            del payload
        save_image(rgb,path,pipe.cfg.base_cfg.output.preview_res)
        row['png']=str(path)
        if row['t_next']!=0:del rgb
    pipe.log['diagnostic_decode_calls']=pipe.den.decode_calls-before
    pipe.log['total_decode_calls']=pipe.den.decode_calls
    pipe.log['stage_preview_seconds']=time.perf_counter()-start
    if rows:
        (Path(rows[0]['latent']).parent/'manifest.json').write_text(json.dumps({
            'stages':rows,'sampling_decode_calls':before,
            'diagnostic_decode_calls':pipe.log['diagnostic_decode_calls'],
            'total_decode_calls':pipe.den.decode_calls,
            'preview_seconds':pipe.log['stage_preview_seconds']},indent=2))
