"""Memory-bounded final VAE decoding with full-image normalization."""

from contextlib import contextmanager
import gc
import torch
from torch import nn
import torch.nn.functional as F
import flux2.autoencoder as ae_module


def conv_rows(x, conv, rows, *, out_device=None):
    if conv.stride != (1, 1) or conv.padding_mode != "zeros" or isinstance(conv.padding, str):
        raise ValueError("Row decode supports stride-one, zero-padded convolutions")
    ph, pw = conv.padding
    dh, dw = conv.dilation
    kh, kw = conv.kernel_size
    height = x.shape[-2] + 2 * ph - dh * (kh - 1)
    width = x.shape[-1] + 2 * pw - dw * (kw - 1)
    device = conv.weight.device
    dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    weight = conv.weight.to(dtype=dtype, memory_format=torch.channels_last)
    bias = None if conv.bias is None else conv.bias.to(dtype)
    out = torch.empty(
        (x.shape[0], conv.out_channels, height, width), device=out_device or x.device, dtype=dtype
    )
    for top in range(0, height, rows):
        stop = min(height, top + rows)
        begin = top - ph
        end = stop - ph + dh * (kh - 1)
        part = x[:, :, max(begin, 0) : min(end, x.shape[-2])].to(
            device=device, dtype=dtype, memory_format=torch.channels_last
        )
        if begin < 0 or end > x.shape[-2]:
            part = F.pad(part, (0, 0, max(-begin, 0), max(end - x.shape[-2], 0)))
        with torch.autocast(device_type=device.type, enabled=False):
            values = F.conv2d(part, weight, bias, 1, (0, pw), conv.dilation, conv.groups)
        out[:, :, top:stop].copy_(values)
        del part, values
    return out


def upsample_conv_rows(x, conv, rows, *, out_device=None):
    """Evaluate conv(nearest_2x(x)) without materializing nearest_2x(x)."""
    if conv.stride != (1, 1) or conv.dilation != (1, 1) or conv.padding_mode != "zeros":
        raise ValueError("Unsupported upsample convolution")
    ph, pw = conv.padding
    kh, kw = conv.kernel_size
    high_h, high_w = x.shape[-2] * 2, x.shape[-1] * 2
    height = high_h + 2 * ph - kh + 1
    width = high_w + 2 * pw - kw + 1
    device = conv.weight.device
    dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    weight = conv.weight.to(dtype=dtype, memory_format=torch.channels_last)
    bias = None if conv.bias is None else conv.bias.to(dtype)
    out = torch.empty(
        (x.shape[0], conv.out_channels, height, width), device=out_device or x.device, dtype=dtype
    )
    for top in range(0, height, rows):
        stop = min(height, top + rows)
        begin = top - ph
        end = stop - ph + kh - 1
        indices = torch.arange(max(begin, 0), min(end, high_h), device=x.device) // 2
        part = x.index_select(-2, indices).to(device=device, dtype=dtype).repeat_interleave(2, dim=-1)
        if begin < 0 or end > high_h:
            part = F.pad(part, (0, 0, max(-begin, 0), max(end - high_h, 0)))
        part = part.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, enabled=False):
            value = F.conv2d(part, weight, bias, 1, (0, pw), 1, conv.groups)
        out[:, :, top:stop].copy_(value)
        del part, value
    return out


def group_stats_rows(x, norm, rows):
    """Whole-image moments, merged in fp64 from fp32 row reductions."""
    batch, channels, height, width = x.shape
    groups = norm.num_groups
    device = norm.weight.device if norm.affine else x.device
    count = 0
    mean = torch.zeros((batch, groups), device=device, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    for top in range(0, height, rows):
        part = x[:, :, top : top + rows].to(device=device, dtype=torch.float32).reshape(batch, groups, -1)
        var, mu = torch.var_mean(part, dim=-1, correction=0)
        n = part.shape[-1]
        delta = mu.double() - mean
        new_count = count + n
        m2 += var.double() * n + delta.square() * (count * n / new_count)
        mean += delta * (n / new_count)
        count = new_count
        del part
    return mean.float(), torch.rsqrt((m2 / count).float() + norm.eps)


def norm_swish_conv_rows(x, norm, conv, rows, *, out_device=None):
    mean, rstd = group_stats_rows(x, norm, rows)
    batch, channels, height, width = x.shape
    groups = norm.num_groups
    device = conv.weight.device
    dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    weight = conv.weight.to(dtype=dtype, memory_format=torch.channels_last)
    bias = None if conv.bias is None else conv.bias.to(dtype)
    ph, pw = conv.padding
    kh, kw = conv.kernel_size
    if conv.stride != (1, 1) or conv.dilation != (1, 1) or (kh - 1, kw - 1) != (2 * ph, 2 * pw):
        raise ValueError("Fused norm convolution needs same-padded stride-one kernels")
    out = torch.empty((batch, conv.out_channels, height, width), device=out_device or x.device, dtype=dtype)
    for top in range(0, height, rows):
        stop = min(height, top + rows)
        begin = max(0, top - ph)
        end = min(height, stop + ph)
        part = (
            x[:, :, begin:end]
            .to(device=device, dtype=torch.float32)
            .reshape(batch, groups, channels // groups, end - begin, width)
        )
        part = (part - mean[:, :, None, None, None]) * rstd[:, :, None, None, None]
        part = part.reshape(batch, channels, end - begin, width)
        if norm.affine:
            part = part * norm.weight[None, :, None, None] + norm.bias[None, :, None, None]
        part = torch.sigmoid(part).mul_(part)
        part = part.to(dtype=dtype, memory_format=torch.channels_last)
        if top - ph < 0 or stop + ph > height:
            part = F.pad(part, (0, 0, max(ph - top, 0), max(stop + ph - height, 0)))
        with torch.autocast(device_type=device.type, enabled=False):
            value = F.conv2d(part, weight, bias, 1, (0, pw), 1, conv.groups)
        out[:, :, top:stop].copy_(value)
        del part, value
    return out


@contextmanager
def row_convolutions(rows, threshold_elements=2**31 - 1):
    """Stream large convolutions while retaining complete feature-map statistics."""
    if rows == 0:
        yield
        return
    from flux2.autoencoder import ResnetBlock, Upsample

    original_conv = nn.Conv2d.forward
    original_block = ResnetBlock.forward
    original_up = Upsample.forward

    def convolution(conv, value):
        if value.is_cuda and conv.stride == (1, 1) and conv.padding_mode == "zeros":
            output_elements = value.shape[0] * conv.out_channels * value.shape[-2] * value.shape[-1]
            if max(value.numel(), output_elements) > threshold_elements:
                return conv_rows(value, conv, rows)
        return original_conv(conv, value)

    def block(module, value):
        if value.is_cuda and value.numel() > threshold_elements:
            hidden = norm_swish_conv_rows(value, module.norm1, module.conv1, rows)
            hidden = norm_swish_conv_rows(hidden, module.norm2, module.conv2, rows)
            shortcut = module.nin_shortcut(value) if module.in_channels != module.out_channels else value
            if hidden.dtype == torch.promote_types(hidden.dtype, shortcut.dtype):
                return hidden.add_(shortcut)
            return shortcut + hidden
        return original_block(module, value)

    def upsample(module, value):
        if value.is_cuda and value.numel() * 4 > threshold_elements:
            return upsample_conv_rows(value, module.conv, rows)
        return original_up(module, value)

    nn.Conv2d.forward = convolution
    ResnetBlock.forward = block
    Upsample.forward = upsample
    try:
        yield
    finally:
        nn.Conv2d.forward = original_conv
        ResnetBlock.forward = original_block
        Upsample.forward = original_up


@torch.no_grad()
def decode_latent(denoiser, latent, rows):
    if denoiser.device.type == "cuda":
        denoiser.model.to("cpu")
        if hasattr(denoiser, "text_encoder"):
            denoiser.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
    original = ae_module.swish
    ae_module.swish = lambda value: torch.sigmoid(value).mul_(value)
    from . import denoiser as denoiser_module

    original_policy = denoiser_module._fast_large_convolutions
    if rows:
        denoiser_module._fast_large_convolutions = lambda: row_convolutions(rows)
    try:
        return denoiser.decode_latent(latent)
    finally:
        ae_module.swish = original
        denoiser_module._fast_large_convolutions = original_policy
