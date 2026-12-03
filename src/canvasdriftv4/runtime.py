"""Scoped decode memory policy; shared FLUX defaults are never edited."""
import gc
import torch
import flux2.autoencoder as ae_module

def decode_with_policy(pipe,latent):
    runtime=pipe.cfg.runtime
    if pipe.device.type=='cuda' and runtime.decode_backbone_offload:
        pipe._report('Offloading backbone/text before one complete VAE decode')
        pipe.den.model.to('cpu')
        if hasattr(pipe.den,'text_encoder'):pipe.den.text_encoder.to('cpu')
        gc.collect();torch.cuda.empty_cache()
    original=ae_module.swish
    if runtime.reuse_decode_buffer:
        def swish(x):
            return original(x) if torch.is_grad_enabled() else torch.sigmoid(x).mul_(x)
        ae_module.swish=swish
    try:return pipe.den.decode_latent(latent)
    finally:ae_module.swish=original
