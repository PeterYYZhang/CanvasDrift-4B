"""Memory-bounded decoder convolutions, preserving full-image normalization/attention.

Only stride-one, zero-padded Conv2d layers are split. Each output row sees its
complete convolution halo; no independently normalized/decoded image tiles.
"""
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F


def conv_rows(x, conv, rows, *, out_device=None):
    if conv.stride != (1,1) or conv.padding_mode != 'zeros' or isinstance(conv.padding,str):
        raise ValueError('Row decode supports stride-one, zero-padded convolutions')
    ph,pw=conv.padding;dh,dw=conv.dilation;kh,kw=conv.kernel_size
    height=x.shape[-2]+2*ph-dh*(kh-1)
    width=x.shape[-1]+2*pw-dw*(kw-1)
    device=conv.weight.device
    dtype=torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    weight=conv.weight.to(dtype=dtype,memory_format=torch.channels_last)
    bias=None if conv.bias is None else conv.bias.to(dtype)
    out=torch.empty((x.shape[0],conv.out_channels,height,width),device=out_device or x.device,dtype=dtype)
    for top in range(0,height,rows):
        stop=min(height,top+rows)
        begin=top-ph;end=stop-ph+dh*(kh-1)
        part=x[:,:,max(begin,0):min(end,x.shape[-2])].to(device=device,dtype=dtype,memory_format=torch.channels_last)
        if begin<0 or end>x.shape[-2]:
            part=F.pad(part,(0,0,max(-begin,0),max(end-x.shape[-2],0)))
        with torch.autocast(device_type=device.type,enabled=False):
            values=F.conv2d(part,weight,bias,1,(0,pw),conv.dilation,conv.groups)
        out[:,:,top:stop].copy_(values)
        del part,values
    return out


def upsample_conv_rows(x, conv, rows, *, out_device=None):
    """Evaluate conv(nearest_2x(x)) without materializing nearest_2x(x)."""
    if conv.stride!=(1,1) or conv.dilation!=(1,1) or conv.padding_mode!='zeros':
        raise ValueError('Unsupported upsample convolution')
    ph,pw=conv.padding;kh,kw=conv.kernel_size
    high_h,high_w=x.shape[-2]*2,x.shape[-1]*2
    height=high_h+2*ph-kh+1;width=high_w+2*pw-kw+1
    device=conv.weight.device
    dtype=torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    weight=conv.weight.to(dtype=dtype,memory_format=torch.channels_last)
    bias=None if conv.bias is None else conv.bias.to(dtype)
    out=torch.empty((x.shape[0],conv.out_channels,height,width),device=out_device or x.device,dtype=dtype)
    for top in range(0,height,rows):
        stop=min(height,top+rows);begin=top-ph;end=stop-ph+kh-1
        indices=torch.arange(max(begin,0),min(end,high_h),device=x.device)//2
        part=x.index_select(-2,indices).to(device=device,dtype=dtype).repeat_interleave(2,dim=-1)
        if begin<0 or end>high_h:part=F.pad(part,(0,0,max(-begin,0),max(end-high_h,0)))
        part=part.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type,enabled=False):
            value=F.conv2d(part,weight,bias,1,(0,pw),1,conv.groups)
        out[:,:,top:stop].copy_(value)
        del part,value
    return out


def group_stats_rows(x,norm,rows):
    """Whole-image moments, merged in fp64 from fp32 row reductions."""
    batch,channels,height,width=x.shape;groups=norm.num_groups
    device=norm.weight.device if norm.affine else x.device
    count=0;mean=torch.zeros((batch,groups),device=device,dtype=torch.float64)
    m2=torch.zeros_like(mean)
    for top in range(0,height,rows):
        part=x[:,:,top:top+rows].to(device=device,dtype=torch.float32).reshape(batch,groups,-1)
        var,mu=torch.var_mean(part,dim=-1,correction=0)
        n=part.shape[-1];delta=mu.double()-mean;new_count=count+n
        m2+=var.double()*n+delta.square()*(count*n/new_count)
        mean+=delta*(n/new_count);count=new_count
        del part
    return mean.float(),torch.rsqrt((m2/count).float()+norm.eps)


def norm_swish_conv_rows(x,norm,conv,rows,*,out_device=None):
    mean,rstd=group_stats_rows(x,norm,rows)
    batch,channels,height,width=x.shape;groups=norm.num_groups
    device=conv.weight.device
    dtype=torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    weight=conv.weight.to(dtype=dtype,memory_format=torch.channels_last)
    bias=None if conv.bias is None else conv.bias.to(dtype)
    ph,pw=conv.padding;kh,kw=conv.kernel_size
    if conv.stride!=(1,1) or conv.dilation!=(1,1) or (kh-1,kw-1)!=(2*ph,2*pw):
        raise ValueError('Fused norm convolution needs same-padded stride-one kernels')
    out=torch.empty((batch,conv.out_channels,height,width),device=out_device or x.device,dtype=dtype)
    for top in range(0,height,rows):
        stop=min(height,top+rows);begin=max(0,top-ph);end=min(height,stop+ph)
        part=x[:,:,begin:end].to(device=device,dtype=torch.float32).reshape(batch,groups,channels//groups,end-begin,width)
        part=(part-mean[:,:,None,None,None])*rstd[:,:,None,None,None]
        part=part.reshape(batch,channels,end-begin,width)
        if norm.affine:part=part*norm.weight[None,:,None,None]+norm.bias[None,:,None,None]
        part=torch.sigmoid(part).mul_(part)
        part=part.to(dtype=dtype,memory_format=torch.channels_last)
        if top-ph<0 or stop+ph>height:
            part=F.pad(part,(0,0,max(ph-top,0),max(stop+ph-height,0)))
        with torch.autocast(device_type=device.type,enabled=False):
            value=F.conv2d(part,weight,bias,1,(0,pw),1,conv.groups)
        out[:,:,top:stop].copy_(value)
        del part,value
    return out


@contextmanager
def row_convolutions(rows=256,threshold_elements=2**31-1,*,cpu_buffers=False,fused_gpu=False):
    if cpu_buffers and fused_gpu:raise ValueError('Choose host or fused GPU buffers')
    from flux2.autoencoder import Upsample,ResnetBlock,Decoder
    original_block=ResnetBlock.forward
    def block(module,x):
        host_input=cpu_buffers and x.device!=module.norm1.weight.device
        if host_input or ((x.is_cuda or cpu_buffers or fused_gpu) and x.numel()>threshold_elements):
            dest='cpu' if cpu_buffers else None
            h=norm_swish_conv_rows(x,module.norm1,module.conv1,rows,out_device=dest)
            h=norm_swish_conv_rows(h,module.norm2,module.conv2,rows,out_device=dest)
            shortcut=module.nin_shortcut(x) if module.in_channels!=module.out_channels else x
            if shortcut.device!=h.device:shortcut=shortcut.to(h.device)
            # The residual input is dead after this block in Decoder. Reuse its
            # fp32 allocation instead of allocating a second 32-GiB output at 8K.
            if fused_gpu and not torch.is_grad_enabled() and shortcut.dtype==torch.promote_types(h.dtype,shortcut.dtype):
                return shortcut.add_(h)
            return h.add_(shortcut) if h.dtype==torch.promote_types(h.dtype,shortcut.dtype) else shortcut+h
        return original_block(module,x)
    original_up=Upsample.forward
    def upsample(module,x):
        host_input=cpu_buffers and x.device!=module.conv.weight.device
        if host_input or ((x.is_cuda or cpu_buffers or fused_gpu) and x.numel()*4>threshold_elements):
            return upsample_conv_rows(x,module.conv,rows,out_device='cpu' if cpu_buffers else None)
        return original_up(module,x)
    original=nn.Conv2d.forward
    def forward(conv,x):
        host_input=cpu_buffers and x.device!=conv.weight.device
        if (x.is_cuda or cpu_buffers or fused_gpu) and conv.stride==(1,1) and conv.padding_mode=='zeros' and (host_input or x.numel()>threshold_elements or
                          x.shape[0]*conv.out_channels*x.shape[-2]*x.shape[-1]>threshold_elements):
            return conv_rows(x,conv,rows,out_device='cpu' if cpu_buffers else None)
        return original(conv,x)
    original_decoder=Decoder.forward
    def decoder(module,z):
        # Same complete decoder and operation order. Only large activation
        # residency and the final norm/swish/conv scratch are streamed.
        z=module.post_quant_conv(z)
        h=module.conv_in(z)
        h=module.mid.block_1(h);h=module.mid.attn_1(h);h=module.mid.block_2(h)
        h=h.to(next(module.up.parameters()).dtype)
        for level in reversed(range(module.num_resolutions)):
            for index in range(module.num_res_blocks+1):
                h=module.up[level].block[index](h)
                if len(module.up[level].attn)>0:h=module.up[level].attn[index](h)
            if level!=0:h=module.up[level].upsample(h)
        if cpu_buffers or h.numel()>threshold_elements:
            return norm_swish_conv_rows(h,module.norm_out,module.conv_out,rows,out_device='cpu' if cpu_buffers else h.device)
        return module.conv_out(F.silu(module.norm_out(h)))
    nn.Conv2d.forward=forward;Upsample.forward=upsample;ResnetBlock.forward=block
    if cpu_buffers or fused_gpu:Decoder.forward=decoder
    try:yield
    finally:
        nn.Conv2d.forward=original;Upsample.forward=original_up;ResnetBlock.forward=original_block
        Decoder.forward=original_decoder


@contextmanager
def streamed_decode(rows,*,cpu_buffers=False,fused_gpu=False):
    """Opt-in replacement for the shared decoder's convolution memory policy."""
    if not rows:
        yield
        return
    import canvasdrift_common.denoiser as denoiser_module
    original=denoiser_module._fast_large_convolutions
    denoiser_module._fast_large_convolutions=lambda:row_convolutions(rows,cpu_buffers=cpu_buffers,fused_gpu=fused_gpu)
    try:yield
    finally:denoiser_module._fast_large_convolutions=original
