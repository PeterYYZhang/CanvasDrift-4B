"""Frozen FLUX.2 Klein primitives; existing callers default to Klein 4B."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from flux2.sampling import batched_prc_img, batched_prc_txt
from flux2.util import load_ae, load_flow_model, load_text_encoder

_MODEL_NAME = "flux.2-klein-4b"
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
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
    """Run int32-overflowing CUDA convs as channels-last.

    PyTorch 2.9 with cuDNN 9.10 selects ``conv2d_grouped_direct_kernel_int64``
    for contiguous NCHW activations above 2^31-1 elements. On this GPU that
    kernel takes about 47s for a 512x2048x2048 convolution; the channels-last
    kernel takes a fraction of a second. Smaller convolutions stay on the
    original path.
    """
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

    def __init__(self, cfg, device: str | torch.device = "cuda", *, model_name: str = _MODEL_NAME):
        if model_name not in ("flux.2-klein-4b", "flux.2-klein-9b"):
            raise ValueError(f"unsupported Klein model: {model_name!r}")
        self.model_name = model_name
        self.cfg = cfg
        self.device = torch.device(device)
        if cfg.dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype: {cfg.dtype!r}")
        if cfg.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dtype = _DTYPES[cfg.dtype]
        self.decode_dtype = getattr(cfg, "decode_dtype", "bf16")
        if self.decode_dtype not in ("fp32", "bf16"):
            raise ValueError("decode_dtype must be fp32 or bf16")
        self.model = load_flow_model(self.model_name, device=self.device).to(dtype=self.dtype)
        # Keep VAE parameters and phase-specific BN statistics in fp32.
        # Decoder autocast changes operation precision, not stored weights.
        self.ae = load_ae(self.model_name, device=self.device).float()
        self.text_encoder = load_text_encoder(self.model_name, device=self.device)
        for module in (self.model, self.ae, self.text_encoder):
            module.eval().requires_grad_(False)
        self.ae_dtype = next(self.ae.parameters()).dtype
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
            self._prompt_cache[prompt] = self.text_encoder([prompt]).to(
                device=self.device, dtype=self.dtype,
            ).detach()
        return self._prompt_cache[prompt]

    @torch.no_grad()
    def predict_velocity(self, latents: Tensor, t: float, prompt_emb: Tensor) -> Tensor:
        """Predict flow velocity for ``[B,C,H,W]`` views, returned in fp32."""
        if latents.ndim != 4 or latents.shape[1] != self.channels:
            raise ValueError(f"latents must have shape [B,{self.channels},H,W]")
        batch, channels, height, width = latents.shape
        if batch < 1:
            raise ValueError("latents must contain at least one view")
        if not 0 <= t <= 1:
            raise ValueError("t must be in [0, 1]")
        if prompt_emb.ndim != 3 or prompt_emb.shape[0] not in (1, batch):
            raise ValueError("prompt_emb must have batch size 1 or match the latent batch")
        outputs = []
        for start in range(0, batch, self.cfg.batch_size):
            stop = min(start + self.cfg.batch_size, batch)
            images = latents[start:stop].to(device=self.device, dtype=self.dtype)
            tokens, ids = batched_prc_img(images)
            context = (
                prompt_emb.expand(stop - start, -1, -1)
                if prompt_emb.shape[0] == 1 else prompt_emb[start:stop]
            )
            context, context_ids = batched_prc_txt(context.to(device=self.device, dtype=self.dtype))
            times = torch.full((stop - start,), t, device=self.device, dtype=self.dtype)
            velocity = self.model(
                x=tokens, x_ids=ids, timesteps=times,
                ctx=context, ctx_ids=context_ids, guidance=torch.ones_like(times),
            )
            self.velocity_forward_calls += 1
            self.velocity_view_predictions += stop - start
            outputs.append(velocity.transpose(1, 2).reshape(-1, channels, height, width).float())
        return torch.cat(outputs, dim=0)

    def _unpack_decode_input(self, packed: Tensor) -> Tensor:
        """Invert fp32 BN and the VAE's spatial packing before decoder autocast."""
        unpacked = self.ae.inv_normalize(packed.float())
        ph, pw = self.ae.ps
        batch, channels, height, width = unpacked.shape
        if channels % (ph * pw):
            raise ValueError("Latent channels must be divisible by the VAE packing area")
        unpacked = unpacked.reshape(batch, channels // (ph * pw), ph, pw, height, width)
        return unpacked.permute(0, 1, 4, 2, 5, 3).reshape(
            batch, channels // (ph * pw), height * ph, width * pw,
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
        use_bf16 = self.device.type == "cuda" and self.decode_dtype == "bf16"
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
            raise RuntimeError(
                f"VAE decoder produced non-finite RGB with decode_dtype={self.decode_dtype}; "
                "the output was not clamped or saved"
            )
        return image.clamp(-1, 1)
