"""One frozen FLUX.2-klein-4B backbone and final VAE decoder."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from flux2.sampling import batched_prc_img, batched_prc_txt
from flux2.util import load_ae, load_flow_model, load_text_encoder

_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
_INT32_MAX = 2**31 - 1


def _conv_per_image_too_large(x: Tensor, conv: nn.Conv2d) -> bool:
    """True when one image cannot be indexed by cuDNN's 32-bit NCHW kernel."""
    if x.ndim != 4 or x.shape[0] == 0:
        return False
    if x.numel() // x.shape[0] > _INT32_MAX:
        return True

    def length(size: int, pad: int, dilation: int, kernel: int, stride: int) -> int:
        return (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1

    out_h = length(x.shape[2], conv.padding[0], conv.dilation[0], conv.kernel_size[0], conv.stride[0])
    out_w = length(x.shape[3], conv.padding[1], conv.dilation[1], conv.kernel_size[1], conv.stride[1])
    return conv.out_channels * out_h * out_w > _INT32_MAX


@contextmanager
def _fast_large_convolutions():
    """Use channels-last convolutions for CUDA tensors requiring 64-bit indexing."""
    original = nn.Conv2d.forward

    def forward(self, x):
        if not (x.is_cuda and _conv_per_image_too_large(x, self)):
            return original(self, x)
        # Cast before the channels-last copy. A fp32 4096^2 map is 16 GiB, and
        # autocast would make that copy and then cast it again.
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled() else x.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            dtype = x.dtype
        x_cl = x.to(dtype=dtype, memory_format=torch.channels_last)
        weight = self.weight.to(dtype=dtype, memory_format=torch.channels_last)
        bias = None if self.bias is None else self.bias.to(dtype=dtype)
        with torch.autocast(device_type="cuda", enabled=False):
            y = F.conv2d(x_cl, weight, bias, self.stride, self.padding, self.dilation, self.groups)
        del x_cl
        return y.contiguous(memory_format=torch.contiguous_format)

    nn.Conv2d.forward = forward
    try:
        yield
    finally:
        nn.Conv2d.forward = original


class FluxDenoiser:
    """Own one frozen backbone, one decoder, and cached prompt embeddings.

    Velocity prediction operates directly on normalized packed latent grids.
    The VAE is used only by the explicit final ``decode_latent`` call.
    """

    def __init__(self, cfg, device: str | torch.device = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        if cfg.dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype: {cfg.dtype!r}")
        self.dtype = _DTYPES[cfg.dtype]
        self.model = load_flow_model(self.device).to(dtype=self.dtype)
        # Keep VAE parameters and phase-specific BN statistics in fp32.
        # Decoder autocast changes operation precision, not stored weights.
        self.ae = load_ae(self.device).float()
        self.text_encoder = load_text_encoder(self.device)
        for module in (self.model, self.ae, self.text_encoder):
            module.eval().requires_grad_(False)
        self.channels = self.model.in_channels
        self._prompt_cache: dict[str, Tensor] = {}
        self.reset_counters()

    def reset_counters(self) -> None:
        self.velocity_forward_calls = 0
        self.velocity_view_predictions = 0
        self.decode_calls = 0

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> Tensor:
        """Return a cached ``[1, text_tokens, context_dim]`` embedding."""
        if prompt not in self._prompt_cache:
            self._prompt_cache[prompt] = (
                self.text_encoder([prompt])
                .to(
                    device=self.device,
                    dtype=self.dtype,
                )
                .detach()
            )
        return self._prompt_cache[prompt]

    @torch.no_grad()
    def predict_velocity(self, latents: Tensor, time: float, prompt_emb: Tensor) -> Tensor:
        """One native-resolution velocity prediction, returned in fp32."""
        if latents.ndim != 4 or latents.shape[:2] != (1, self.channels):
            raise ValueError(f"latents must have shape [1,{self.channels},H,W]")
        if not 0 < time <= 1 or prompt_emb.ndim != 3 or prompt_emb.shape[0] != 1:
            raise ValueError("Expected a positive flow time and a single prompt embedding")
        _, channels, height, width = latents.shape
        tokens, ids = batched_prc_img(latents.to(device=self.device, dtype=self.dtype))
        context, context_ids = batched_prc_txt(prompt_emb.to(device=self.device, dtype=self.dtype))
        times = torch.full((1,), time, device=self.device, dtype=self.dtype)
        velocity = self.model(
            x=tokens,
            x_ids=ids,
            timesteps=times,
            ctx=context,
            ctx_ids=context_ids,
            guidance=torch.ones_like(times),
        )
        self.velocity_forward_calls += 1
        self.velocity_view_predictions += 1
        return velocity.transpose(1, 2).reshape(1, channels, height, width).float().contiguous()

    def _unpack_decode_input(self, packed: Tensor) -> Tensor:
        """Invert fp32 BN and the VAE's spatial packing before decoder autocast."""
        unpacked = self.ae.inv_normalize(packed.float())
        ph, pw = self.ae.ps
        batch, channels, height, width = unpacked.shape
        if channels % (ph * pw):
            raise ValueError("Latent channels must be divisible by the VAE packing area")
        unpacked = unpacked.reshape(batch, channels // (ph * pw), ph, pw, height, width)
        return unpacked.permute(0, 1, 4, 2, 5, 3).reshape(
            batch,
            channels // (ph * pw),
            height * ph,
            width * pw,
        )

    @torch.no_grad()
    def decode_latent(self, latent: Tensor) -> Tensor:
        """Decode once, using optional CUDA bf16 only inside the image decoder.

        CPU decoding stays in fp32. Phase-specific inverse normalization and
        unpacking always run in fp32, and non-finite RGB is rejected before
        the display-range clamp can hide an infinity.
        """
        if latent.ndim != 3 or latent.shape[0] != self.channels:
            raise ValueError(f"latent must have shape [{self.channels},H,W]")
        use_bf16 = self.device.type == "cuda"
        with _fast_large_convolutions():
            with torch.autocast(device_type=self.device.type, enabled=False):
                packed = latent[None].to(device=self.device, dtype=torch.float32)
                if use_bf16:
                    decoder_input = self._unpack_decode_input(packed)
                else:
                    image = self.ae.decode(packed)
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    image = self.ae.decoder(decoder_input)
        self.decode_calls += 1
        image = image[0].float()
        if not torch.isfinite(image).all():
            raise RuntimeError("The VAE decoder produced non-finite RGB")
        return image.clamp(-1, 1)
