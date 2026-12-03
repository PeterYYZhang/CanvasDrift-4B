"""V3-identical LR prefix handoff; optional continuation used only as a reference."""
import torch
from flux2.sampling import get_schedule
from canvasdrift_common.seeds import derive_gen
from canvasdrift_common.latent_ops import split_flow_state, resize_clean_latent, lift_noise

def noise(den, seed, tag, side):
    return torch.randn((den.channels,side,side),device=den.device,dtype=torch.float32,
                       generator=derive_gen(seed,'v2',tag,device=den.device))

@torch.no_grad()
def handoff_and_reference(den, cfg, prompt, seed, *, handoff_noise=None, return_lr_clean=False, initial_side=None, velocity_predictor=None, signal_resizer=None, schedule_image_seq_len=None, lr_state_observer=None):
    b=cfg.base_cfg
    schedule=getattr(den,'native_schedule',get_schedule)
    seq_len=b.R**2 if schedule_image_seq_len is None else schedule_image_seq_len
    if type(seq_len) is not int or seq_len<1:
        raise ValueError('Schedule image sequence length must be a positive integer')
    times=list(schedule(cfg.reference.lr_full_steps,seq_len)); times[0],times[-1]=1.,0.
    initial_side=b.R if initial_side is None else initial_side
    if type(initial_side) is not int or initial_side < b.R or initial_side % b.R or b.side % initial_side:
        raise ValueError('Initial latent side must be a native multiple dividing the handoff canvas')
    predict=den.predict_velocity if velocity_predictor is None else velocity_predictor
    low=noise(den,seed,'lr_noise',initial_side)
    for i in range(cfg.lr_steps):
        velocity=predict(low[None],times[i],prompt)[0].float()
        low=low+(times[i+1]-times[i])*velocity
    handoff_t=times[cfg.lr_steps]
    clean,estimated_noise=split_flow_state(low,handoff_t,velocity)
    if lr_state_observer is not None:
        # Optional observation of the ACTUAL LR endpoint before any lifting.
        # Give independent storage so an observer cannot change the sampler.
        lr_state_observer(low.detach().clone(),clean.detach().clone(),handoff_t)
    initial=(resize_clean_latent(clean,b.side//initial_side,den.ae,mode=b.signal_lift)
             if signal_resizer is None else signal_resizer(clean,b.side,den.ae,b.signal_lift)).float()
    eta=noise(den,seed,'handoff_noise',b.side) if handoff_noise is None else handoff_noise
    high_noise=lift_noise(estimated_noise,eta,b.side//initial_side,space=b.noise_lift)
    state=(1-handoff_t)*initial+handoff_t*high_noise
    reference=None
    if cfg.reference.enabled:
        reference=low.clone()
        for i in range(cfg.lr_steps,len(times)-1):
            v=predict(reference[None],times[i],prompt)[0].float()
            reference=reference+(times[i+1]-times[i])*v
        reference=reference.detach()
    result=(state,initial,reference,times)
    return (*result,clean.detach()) if return_lr_clean else result
