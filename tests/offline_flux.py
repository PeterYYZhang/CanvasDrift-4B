"""Shared offline FLUX fixture for V4 and CLEAR correctness tests."""
import torch
import torch.nn.functional as F
from torch import nn
from flux2.model import Flux2,Flux2Params

class DecodeOnlyAE(nn.Module):
    """Identity-normalized packed VAE; RGB encoding must never be used."""

    ps = (2, 2)

    def normalize(self, x):
        return x

    def inv_normalize(self, x):
        return x

    def encode(self, *args, **kwargs):
        raise AssertionError("V4 must not execute VAE encode")


class OfflineDenoiser:
    """Oracle velocity and a tiny real FLUX backbone for feature gradients."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.channels = 128
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1207)
            self.model = Flux2(Flux2Params(
                in_channels=self.channels, context_in_dim=12, hidden_size=32,
                num_heads=2, depth=1, depth_single_blocks=1,
                axes_dim=[4, 4, 4, 4], mlp_ratio=1.0, use_guidance_embed=False,
            )).eval()
        self.ae = DecodeOnlyAE()
        self.reset_counters()

    def reset_counters(self):
        self.velocity_forward_calls = 0
        self.velocity_view_predictions = 0
        self.decode_calls = 0
        self.velocity_records = []
        self.decoded_latents = []
        self.encoded_prompts = []

    def encode_prompt(self, prompt):
        self.encoded_prompts.append(prompt)
        return torch.linspace(-0.5, 0.5, 36).reshape(1, 3, 12)

    @torch.no_grad()
    def predict_velocity(self, latents, t, prompt_emb):
        if t <= 0:
            raise AssertionError("The velocity model must never run at terminal t=0")
        self.velocity_records.append((tuple(latents.shape), float(t)))
        self.velocity_forward_calls += (len(latents) + self.cfg.batch_size - 1) // self.cfg.batch_size
        self.velocity_view_predictions += len(latents)
        # A clean signal outside the RGB range detects erroneous latent clamps.
        return (latents - torch.full_like(latents, 3.25)) / t

    @torch.no_grad()
    def decode_latent(self, latent):
        self.decode_calls += 1
        self.decoded_latents.append(latent.detach().clone())
        return F.interpolate(latent[None, :3], scale_factor=16, mode="nearest")[0].tanh()
